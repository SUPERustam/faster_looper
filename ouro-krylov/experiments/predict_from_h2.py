"""Calibrate on train, select k on development and evaluate once on validation."""

import argparse
import random
import time
from pathlib import Path

import torch
from evaluate import KS, finalize, fit, freeze, read, write
from krylov import arnoldi, restricted
from model import (
    candidate_batches,
    get_states,
    likelihoods,
    load_model,
    make_batch,
    one_pass,
    set_depth,
)


def measure(
    model, smooth, states, params, batch, valid, scored, ks, coeff, fit=False, verify=False
):
    x = states[1].float()
    seed = (x - states[0].float()) * valid

    def apply(v):
        return torch.func.jvp(lambda z: one_pass(smooth, z, params), (x,), (v,))[1]

    Q, dims = arnoldi(apply, seed, valid, max(ks))
    b, t, L, active, last = restricted(Q, dims, scored)
    scale = seed.square().sum(-1).cumsum(1)[b, t].sqrt()
    lens = [len(target) for *_, target in batch]
    targets = torch.tensor([v for *_, ys in batch for v in ys], device=x.device)
    checks = {}
    if verify:
        # Compare with a separately built space on a genuinely shortened prompt.
        p = int(t[0]) + 1
        kw = {}
        for name, val in params.items():
            kw[name] = dict(
                val,
                position_embeddings=tuple(v[:, :p] for v in val["position_embeddings"]),
                cache_position=val["cache_position"][:p],
                position_ids=val["position_ids"][:, :p],
            )
            if val["attention_mask"] is not None:
                kw[name]["attention_mask"] = val["attention_mask"][..., :p, :p]
        z = x[:1, :p]
        qa, da = arnoldi(
            lambda v: torch.func.jvp(lambda inp: one_pass(smooth, inp, kw), (z,), (v,))[1],
            seed[:1, :p],
            valid[:1, :p],
            max(ks),
        )
        d = int(da[0])
        assert d == int(active[0].sum())
        actual = qa[0, :d, -1]
        err = (
            ((actual - last[0, :d]).norm(dim=-1) / actual.norm(dim=-1).clamp_min(1e-12))
            .max()
            .item()
            if d
            else 0
        )
        checks["physical_prefix_max_rel"] = err
        assert err < 0.01, err
    rows = [
        {"doc_id": doc, "choice": c, "dim": int(d), "prefix_dims": dd}
        for (doc, c, *_), d, dd in zip(
            batch, dims.tolist(), [v.sum(-1).tolist() for v in active.split(lens)]
        )
    ]
    if fit:
        delta = (states[3].float() - x) * valid
        raw = torch.einsum("bksd,bsd->bsk", Q, delta).double().cumsum(1)[b, t]
        a = torch.linalg.solve_triangular(L, raw.unsqueeze(-1), upper=False).squeeze(-1) * active
        # The orthonormal basis diagonalizes the normal equations of the requested LS fit.
        numerator = (a * scale[:, None]).split(lens)
        denominator = (active * scale.double().square()[:, None]).split(lens)
        for row, num, den in zip(rows, numerator, denominator):
            row.update(numerator=num.mean(0).tolist(), denominator=den.mean(0).tolist())
    else:
        selected = x[b, t]
        for k in ks:
            pred = selected + (last[:, :k] * (coeff[:k] * scale[:, None])[:, :, None]).sum(1)
            scores = likelihoods(model.lm_head, pred, targets, lens).tolist()
            for row, score in zip(rows, scores):
                row[str(k)] = score
    return rows, checks


def run_quality(stage, model, smooth, requests, out, shard):
    fit = stage == "fit"
    weights = None if fit else torch.tensor(read(out / "weights.json"), device="cuda")
    if stage == "validation":
        protocol = read(out / "frozen.json")
        assert protocol["coefficients"] == weights.tolist() or torch.equal(
            torch.tensor(protocol["coefficients"]), weights.cpu()
        )
    set_depth(model, 4 if fit else 2)
    for start in range(128 * shard, len(requests), 256):
        idx = start // 128
        name = f"{stage}-{idx:02d}.json"
        if (out / name).is_file():
            continue
        batch = requests[start : start + 128]
        ids, valid, scored = make_batch(batch)
        states, params = get_states(model, ids, True)
        native = {}
        if not fit:
            # Teacher is a separate baseline run outside the prediction code and all timers.
            set_depth(model, 4)
            teacher, _ = get_states(model, ids, False)
            set_depth(model, 2)
            b, t = scored.nonzero(as_tuple=True)
            lens = [len(ys) for *_, ys in batch]
            targets = torch.tensor([v for *_, ys in batch for v in ys], device=ids.device)
            for tag, hidden in [("native2", states[1]), ("native4", teacher[3])]:
                native[tag] = likelihoods(model.lm_head, hidden[b, t], targets, lens).tolist()
            del teacher
        rows = []
        for offset in range(0, len(batch), 16):
            sl = slice(offset, offset + 16)
            r, check = measure(
                model,
                smooth,
                [h[sl] for h in states],
                params,
                batch[sl],
                valid[sl],
                scored[sl],
                KS,
                weights,
                fit=fit,
                verify=(idx == 0 and offset == 0),
            )
            if check:
                write(out, stage + "-prefix-check.json", check)
            rows.extend(r)
        for tag, values in native.items():
            for r, v in zip(rows, values):
                r[tag] = v
        write(out, name, rows)
        print(f"{stage} batch {idx}: {len(rows)} candidates", flush=True)


def timed(model, smooth, requests, out, shard):
    weights = torch.tensor(read(out / "weights.json"), device="cuda")
    measurements = []
    # Preserve the two original timing groups, even on a single device.
    for index, fraction in enumerate((0.15, 0.45, 0.75, 0.9)):
        if index % 2 != shard:
            continue
        request = requests[int(len(requests) * fraction)]
        batch = [request]
        ids, valid, scored = make_batch(batch)
        b, t = scored.nonzero(as_tuple=True)
        targets = torch.tensor(request[3], device=ids.device)
        lens = [len(request[3])]
        modes = ["native2", "native4", *KS]
        for rep in range(4):
            random.Random(901 + index * 11 + rep).shuffle(modes)
            for mode in modes:
                dense = isinstance(mode, str)
                set_depth(model, 4 if mode == "native4" else 2)
                torch.cuda.synchronize()
                start = time.perf_counter()
                states, params = get_states(model, ids, not dense and mode != 1)
                if dense:
                    score = likelihoods(model.lm_head, states[-1][b, t], targets, lens)
                elif mode == 1:
                    x = states[1][b, t].float()
                    score = likelihoods(
                        model.lm_head, x + weights[0] * (x - states[0][b, t].float()), targets, lens
                    )
                else:
                    # Only the requested directions exist on this timed path.
                    x = states[1].float()
                    seed = (x - states[0].float()) * valid

                    def apply(v, x=x, params=params):
                        return torch.func.jvp(lambda z: one_pass(smooth, z, params), (x,), (v,))[1]

                    Q, dims = arnoldi(apply, seed, valid, mode)
                    b, t, _, _, last = restricted(Q, dims, scored)
                    scale = seed.square().sum(-1).cumsum(1)[b, t].sqrt()
                    pred = x[b, t] + (last * (weights[:mode] * scale[:, None])[:, :, None]).sum(1)
                    score = likelihoods(model.lm_head, pred, targets, lens)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000
                assert torch.isfinite(score).all()
                if rep:
                    measurements.append(
                        {
                            "method": str(mode),
                            "group": index,
                            "shard": shard,
                            "length": ids.shape[1],
                            "ms": ms,
                        }
                    )
        write(out, f"timing-{index}.json", measurements[-24:])
        print("timed group", index, flush=True)


@torch.no_grad()
def main(root):
    torch.set_float32_matmul_precision("highest")
    out = root / "h2_to_h4"
    out.mkdir(exist_ok=False)
    for name in (
        "fit-prompts.json",
        "dev-prompts.json",
        "validation-prompts.json",
        "protocol.json",
    ):
        write(out, name, read(root / name))
    model, smooth = load_model()
    for stage in ("fit", "dev", "time", "validation"):
        split = "dev" if stage == "time" else stage
        requests = candidate_batches(read(out / f"{split}-prompts.json"))
        for shard in (0, 1):
            if stage == "time":
                timed(model, smooth, requests, out, shard)
            else:
                run_quality(stage, model, smooth, requests, out, shard)
        if stage == "fit":
            fit(out)
        elif stage == "time":
            freeze(out)
        elif stage == "validation":
            finalize(out, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
