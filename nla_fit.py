"""Fit per-pass orthogonal input bases and test the December 13 projection proposal."""
import argparse
from pathlib import Path

import numpy as np
import torch

from method_subspace import exact_svd, indices_by_article, measured, orth, save_csv
from ouro import load_model
from pilot import open_run
from projection import stacked_weight
from speed_quality import RANKS

TOLERANCES = (.10, .25, .50)


def output_basis(z, r, v):
    # v lives in compact output coordinates (W = U R). Pull it back to input
    # space, then take descent steps on the actual constrained projection loss.
    b = orth(r.T @ v)
    target = z @ r.T
    for _ in range(2):
        residual = target - (z @ b) @ (r @ b).T
        grad = z.T @ (residual @ (r @ b)) + r.T @ (residual.T @ (z @ b))
        tangent = grad - b @ (b.T @ grad)
        step = 0.25 * b.norm() / tangent.norm().clamp_min(1e-12)
        loss = residual.square().sum()
        for _ in range(8):
            candidate = orth(b + step * tangent)
            trial = target - (z @ candidate) @ (r @ candidate).T
            if trial.square().sum() < loss:
                b = candidate
                break
            step *= .5
    return b


def block_power(matrix, rank, seed):
    # Ritz extraction in the oversampled subspace gives an ordered rank-r basis.
    generator = torch.Generator(device=matrix.device).manual_seed(seed)
    q = orth(torch.randn(matrix.shape[1], rank + 8, device=matrix.device, generator=generator))
    for k in range(1, 5):
        q = orth(matrix.T @ orth(matrix @ q))
        if k in (2, 4):
            small = matrix @ q
            _, v = torch.linalg.eigh(small.T @ small)
            yield k, q @ v[:, -rank:]


def cur_factors(matrix, left, vt, output_axes, rank, seed):
    # Leverage-sampled physical rows and output channels. Rows are represented
    # in the isometric QR coordinates; columns remain actual output channels.
    gen = torch.Generator(device=matrix.device).manual_seed(seed)
    rows = torch.multinomial(left[:, :rank].square().sum(1), rank, generator=gen)
    cols = torch.multinomial((output_axes @ vt[:rank].T).square().sum(1), rank, generator=gen)
    selector = output_axes[cols].T.contiguous()
    row_matrix = matrix[rows]
    columns = matrix @ selector
    core = torch.linalg.lstsq(columns, matrix, driver="gels").solution
    # row_matrix has few rows; use an SVD pseudo-inverse for the selected rows.
    return selector, (core @ torch.linalg.pinv(row_matrix, rtol=1e-5)) @ row_matrix


def error_stats(residual, signal):
    error = residual.norm(dim=1)
    per_token = error / signal.clamp_min(1e-12)
    return dict(relative_rms=(error.norm() / signal.norm()).item(),
                p95=per_token.quantile(.95).item(), worst=per_token.max().item())


def fit_site(z, valid, test, signals, weight_q, r, w_norm, seed, dump):
    target = z @ r.T
    hold = {"validation": valid, "test": test}
    rows = []
    def record(label, rank, predict, ms, peak, basis=None):
        for split, x in hold.items():
            residual = x @ r.T - predict(x)
            stats = error_stats(residual, signals[split])
            bound = ratio = None
            if basis is not None:
                input_res = x - (x @ basis) @ basis.T
                upper = w_norm * input_res.norm(dim=1)
                bound = (upper.norm() / signals[split].norm()).item()
                ratio = (residual.norm(dim=1) / upper.clamp_min(1e-12)).max().item()
                if ratio > 1.001:
                    raise RuntimeError(f"Projection error bound violated: {ratio}")
            rows.append(dict(split=split, solver=label, rank=rank, fit_ms=ms,
                             fit_peak_mib=peak, bound_relative_rms=bound, max_error_to_bound=ratio, **stats))
    (u, s, vt), svd_ms, svd_mem = measured(lambda: exact_svd(target))
    for rank in RANKS:
        v = vt[:rank].T.contiguous()
        record("output_svd_oracle", rank, lambda x: ((x @ r.T) @ v) @ v.T, svd_ms, svd_mem)
        basis, ms, mem = measured(lambda: output_basis(z, r, v))
        record("output_svd_projector", rank, lambda x: (x @ basis) @ (r @ basis).T,
               svd_ms + ms, max(svd_mem, mem), basis)
        (selector, right), ms, mem = measured(lambda: cur_factors(target, u, vt, weight_q, rank, seed + rank))
        record("output_cur", rank, lambda x: ((x @ r.T) @ selector) @ right,
               svd_ms + ms, max(svd_mem, mem))
        for objective, matrix in (("output", target), ("input", z)):
            iterator = block_power(matrix, rank, seed + rank)
            elapsed, peak = 0., 0.
            for _ in range(2):
                (k, basis), ms, mem = measured(lambda: next(iterator))
                elapsed += ms
                peak = max(peak, mem)
                refine_ms, refine_mem = 0., 0.
                if objective == "output":
                    basis, refine_ms, refine_mem = measured(lambda: output_basis(z, r, basis))
                label = f"{objective}_power{k}"
                record(label, rank, lambda x: (x @ basis) @ (r @ basis).T,
                       elapsed + refine_ms, max(peak, refine_mem), basis)
                if k == 4 and (objective == "output" or rank in (32, 1024)):
                    dump[label, rank] = basis.cpu()
    return rows, s.cpu().numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/tmp/Ouro-1.4B"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bases", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.bases.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    model, _ = load_model(args.model, "cuda", torch.bfloat16)
    meta = open_run(args.run)
    steps = meta["steps"]
    samples = {split: indices_by_article(rows//steps, steps, 8 if split == "calibration" else 16, seed)
               for seed, (split, rows) in enumerate(meta["rows_per_pass"].items(), 7)}
    np.savez(args.out / "sample-indices.npz", **samples)
    for layer in meta["layers"]:
        destination = args.out / f"sites-{layer:02}.csv"
        if destination.exists() and (args.bases / f"{layer:02}.pt").exists():
            continue
        w = stacked_weight(model.model.layers[layer].mlp)
        u, r = torch.linalg.qr(w, mode="reduced")
        w_norm = torch.linalg.svdvals(r)[0]
        traces = {split: torch.from_numpy(np.load(args.run / "traces" / f"{split}-{layer:02}.npy",
                                                 mmap_mode="r")[indices]).cuda()
                  for split, indices in samples.items()}
        records, spectra, bases = [], {}, {}
        for pass_no in (2, 3, 4):
            current = {split: t[:, pass_no-1].contiguous() for split, t in traces.items()}
            signals = {split: (current[split] @ r.T).norm(dim=1) for split in ("validation", "test")}
            for method in ("direct", "anchored"):
                x = {split: (v - traces[split][:, 0] if method == "anchored" else v)
                     for split, v in current.items()}
                dump = {}
                metrics, spectrum = fit_site(x["calibration"], x["validation"], x["test"], signals, u, r,
                                             w_norm, 137+layer, dump)
                for split in signals:
                    if method == "anchored":
                        metrics.append(dict(split=split, solver="anchor_only", rank=0, fit_ms=0., fit_peak_mib=0.,
                                            bound_relative_rms=None, max_error_to_bound=None,
                                            **error_stats(x[split] @ r.T, signals[split])))
                records.extend(dict(layer=layer, pass_no=pass_no, method=method, **m) for m in metrics)
                spectra[f"{method}_pass{pass_no}"] = spectrum
                bases.update({(method, pass_no, solver, rank): b for (solver, rank), b in dump.items()})
        np.savez_compressed(args.out / f"spectra-{layer:02}.npz", **spectra)
        torch.save(bases, args.bases / f"{layer:02}.pt")
        save_csv(destination, records)
        print(f"Fitted and checked layer {layer+1}/24", flush=True)


if __name__ == "__main__":
    main()
