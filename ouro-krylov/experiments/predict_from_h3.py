"""Use H3 minus H2 and the pass Jacobian at H3 to predict H4."""

import argparse
import random
import time
from pathlib import Path

import torch
from evaluate import read, report_h3, write
from krylov import basis_at
from model import (
    candidate_batches,
    get_states,
    likelihoods,
    load_model,
    make_batch,
    set_depth,
)


def next_params(kwargs):
    # All prefill passes share the masks and RoPE. The fourth pass is index 3.
    return {key: dict(value, current_ut=3) for key, value in kwargs.items()}


def prefix_basis(smooth, states, kwargs, valid, scored, verify):
    x = states[2].float()
    seed = (states[2].float() - states[1].float()) * valid
    update = (states[3].float() - x) * valid
    basis, _ = basis_at(smooth, x, seed, valid, kwargs, 4)
    a = torch.stack(basis, dim=-1)
    b, t = scored.nonzero(as_tuple=True)
    # A causal operator commutes with restriction to an input prefix on its output prefix.
    # Restricting the four Arnoldi columns thus preserves each nested Krylov span.
    # Reorthonormalize for each scored prefix so future suffix tokens cannot set its coefficients.
    gram = torch.einsum("bsdi,bsdj->bsij", a, a).cumsum(1)[b, t]
    L = torch.linalg.cholesky(gram)
    qlast = torch.linalg.solve_triangular(L, a[b, t].transpose(1, 2), upper=False).transpose(1, 2)
    inner = (a * update.unsqueeze(-1)).sum(dim=2).cumsum(1)[b, t]
    oracle = torch.linalg.solve_triangular(L, inner.unsqueeze(-1), upper=False).squeeze(-1)
    scale = seed.square().sum(-1).cumsum(1)[b, t].sqrt()
    energy = update.square().sum(-1).cumsum(1)[b, t]
    err = None
    if verify:
        # Independent JVP/Arnoldi on a physically sliced prefix.
        cand = 0
        pos = int(scored[cand].nonzero()[0].item())
        p = pos + 1
        kw = {}
        for name, value in kwargs.items():
            kw[name] = dict(
                value,
                position_embeddings=tuple(e[:, :p] for e in value["position_embeddings"]),
                cache_position=value["cache_position"][:p],
                position_ids=value["position_ids"][:, :p],
            )
            if value["attention_mask"] is not None:
                kw[name]["attention_mask"] = value["attention_mask"][..., :p, :p]
        direct, _ = basis_at(smooth, x[:1, :p], seed[:1, :p], valid[:1, :p], kw, 4)
        ref = torch.stack([q[0, -1] for q in direct], dim=-1)
        err = float(((ref - qlast[0]).norm(dim=0) / ref.norm(dim=0)).max())
        assert err < 0.002, err
    return b, t, qlast, oracle, scale, energy, err


def evaluate_micro(model, smooth, batch, states, kwargs, valid, scored, weights, verify):
    b, t, q, oracle, scale, energy, error = prefix_basis(
        smooth, states, kwargs, valid, scored, verify
    )
    lens = [len(target) for *_, target in batch]
    if weights is None:
        coef = (oracle / scale[:, None]).split(lens)
        return [v.mean(0).tolist() for v in coef], error
    target = torch.tensor([v for *_, ys in batch for v in ys], device=q.device)
    x = states[2][b, t].float()

    def score(v):
        return likelihoods(model.lm_head, v, target, lens)

    columns = {"native3": score(x), "native4": score(states[3][b, t])}
    for k in (1, 2, 4):
        name = f"k{k}"
        coef = scale[:, None] * weights[:k]
        # Only the diagnostic energy uses the true fourth-pass displacement.
        columns[name] = score(x + (q[:, :, :k] * coef[:, None, :]).sum(-1))
        fractions = oracle[:, :k].square().sum(1) / energy
        columns[name + "_energy"] = torch.stack([s.mean() for s in fractions.split(lens)])
    data = torch.stack(list(columns.values()), dim=1).cpu().tolist()
    return [
        dict(doc_id=i, choice=c, n=len(ys), **dict(zip(columns, v)))
        for (i, c, ctx, ys), v in zip(batch, data)
    ], error


def latency(model, smooth, requests, weights):
    result = []
    # Batch one, uncached prompt to next-token logits. Interleave, warm up, synchronize.
    for frac in (0.15, 0.45, 0.75, 0.9):
        i = int(len(requests) * frac)
        ctx = requests[i][2]
        ids = torch.tensor([ctx], device="cuda")
        mask = torch.ones((1, len(ctx), 1), dtype=torch.bool, device="cuda")
        methods = ["native3", "native4", "k1", "k2", "k4"]
        for rep in range(5):
            random.Random(i + rep).shuffle(methods)
            for name in methods:
                set_depth(model, 4 if name == "native4" else 3)
                torch.cuda.synchronize()
                start = time.perf_counter()
                hs, kwargs = get_states(model, ids, name in ("k2", "k4"))
                if name.startswith("native"):
                    last = hs[-1][:, -1]
                elif name == "k1":
                    x = hs[2][:, -1].float()
                    last = x + weights[0] * (x - hs[1][:, -1].float())
                else:
                    seed = hs[2].float() - hs[1].float()
                    directions, scale = basis_at(
                        smooth, hs[2].float(), seed, mask, next_params(kwargs), int(name[1:])
                    )
                    last = hs[2][:, -1].float() + sum(
                        scale[:, 0] * weights[j] * q[:, -1] for j, q in enumerate(directions)
                    )
                model.lm_head(last.to(model.lm_head.weight.dtype)).argmax(-1)
                torch.cuda.synchronize()
                if rep:
                    result.append(
                        {
                            "method": name,
                            "length": len(ctx),
                            "ms": (time.perf_counter() - start) * 1000,
                        }
                    )
    return result


@torch.no_grad()
def main(root):
    torch.set_float32_matmul_precision("highest")
    calibration = set(read(root / "calibration_questions.json"))
    raw = read(root / "reference.json")
    old = {r["doc_id"]: r["scores"] for r in raw}
    requests = candidate_batches(raw)
    out = root / "h3_to_h4"
    out.mkdir(exist_ok=False)
    model, smooth = load_model()
    errors = []
    train = []
    weights = None
    for stage in ("train", "test"):
        for start in range(0, len(requests), 128):
            batch = requests[start : start + 128]
            ids, valid, scored = make_batch(batch)
            states, kwargs = get_states(model, ids, True)
            indices = [
                i for i, r in enumerate(batch) if (r[0] in calibration) == (stage == "train")
            ]
            records = []
            for offset in range(0, len(indices), 16):
                ix = indices[offset : offset + 16]
                rows, err = evaluate_micro(
                    model,
                    smooth,
                    [batch[i] for i in ix],
                    [h[ix] for h in states],
                    next_params(kwargs),
                    valid[ix],
                    scored[ix],
                    weights,
                    offset == 0,
                )
                errors.append(err) if err is not None else None
                records.extend(rows)
            if stage == "train":
                train.extend(records)
            else:
                for r in records:
                    for d in (3, 4):
                        assert r[f"native{d}"] == old[r["doc_id"]][str(d)][r["choice"]], r
                write(out, f"recent-{start // 128:02d}.json", records)
            print(f"{stage} batch {start // 128}", flush=True)
        if stage == "train":
            assert len(train) == 512
            weights = torch.tensor(train, device="cuda").mean(0)
            write(out, "coefficients.json", weights.tolist())
    write(out, "prefix-check.json", errors)
    times = latency(model, smooth, [r for r in requests if r[0] not in calibration], weights)
    write(out, "timing.json", times)

    report_h3(root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
