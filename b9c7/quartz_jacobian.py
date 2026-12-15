"""CPU audit of diagonal and row-stationary attention Jacobian proxies."""
import json
import math
import os
from pathlib import Path

import torch

BASE = Path(os.environ["BASE"])
OUT = Path(os.environ["OUT"])
N = 8192
DIM = 128
BULK = slice(8, N - 56)
HEADS = [0, 1, 6, 7, 14, 15, 22, 23, 30, 31, 46, 47]
RANKS = (64, 96, 112)


def report(**fields):
    print("::orx:: " + json.dumps(fields), flush=True)


def load(split, j):
    trace = torch.load(BASE / "traces" / f"{split}{j}_0.pt", mmap=True, weights_only=True)
    assert trace["prompt"].shape == (1, N)
    return trace


def centered(rows):
    mean = rows.mean(-2, keepdim=True).bfloat16().float()
    return rows - mean


def cube(trace, field, bulk=False):
    x = trace[field]
    return (x[:, :, BULK, :] if bulk else x)[HEADS].float()


def fit():
    totals = [0, 0]
    for j in range(4):
        trace = load("train", j)
        for i, field in enumerate(("k", "v")):
            z = centered(cube(trace, field, bulk=True))
            totals[i] += z.mT @ z
        report(step=j + 1)
    return [torch.linalg.eigh(gram)[1].flip(-1).contiguous() for gram in totals]


def residual(rows, basis):
    z = centered(rows)
    coefficients = (z @ basis).bfloat16().float()
    return coefficients @ basis.mT.bfloat16().float() - z


def audit(trace, bases, j, rng):
    query, key, value = (cube(trace, name) for name in ("q", "k", "v"))
    logits = query @ key.mT / math.sqrt(DIM)
    mask = torch.arange(key.size(-2))[None, :] <= torch.arange(N, N + query.size(-2))[:, None]
    logits.masked_fill_(~mask, -torch.inf)
    probability = logits.softmax(-1)
    output = probability @ value
    p = probability[..., BULK]
    p2 = p.square()
    value_bulk = value[..., BULK, :]
    distance2 = (output.square().sum(-1, keepdim=True) + value_bulk.square().sum(-1).unsqueeze(-2)
                 - 2 * output @ value_bulk.mT).clamp_min(0)
    key_weight = (p2 * distance2).sum(-1) / p.size(-1)
    val_weight = p2.sum((-2, -1)) / p.size(-1)

    for rank in RANKS:
        dk, dv = [residual(x[..., BULK, :], b[..., :rank]) for x, b in zip((key, value), bases)]
        ds = query @ dk.mT / math.sqrt(DIM)
        diag_key = (p2 * ds.square() * distance2).sum((-2, -1))
        diag_val = (p2 @ dv.square().sum(-1, keepdim=True)).sum((-2, -1))
        row_dot = (value_bulk * dv).sum(-1).unsqueeze(-2) - output @ dv.mT
        diag_cross = 2 * (p2 * ds * row_dot).sum((-2, -1))
        stationary_key = (key_weight * ds.square().sum(-1)).sum(-1)
        stationary_val = val_weight * dv.square().sum((-2, -1))
        for mode, seed in [("coherent", None), *(("row_sign", i) for i in range(4))]:
            if seed is None:
                key_change, value_change = ds, dv
            else:
                signs = (torch.randint(0, 2, dk.shape[:-1], generator=rng) * 2 - 1).float()
                key_change, value_change = ds * signs.unsqueeze(-2), dv * signs.unsqueeze(-1)
            key_gain = p * key_change
            linear_key = key_gain @ value_bulk - key_gain.sum(-1, keepdim=True) * output
            linear_val = p @ value_change
            linear = linear_key + linear_val
            for scale in ((0.25, 1.0) if seed is None else (1.0,)):
                modified_logits = logits.clone()
                modified_logits[..., BULK] += scale * key_change
                modified_p = modified_logits.softmax(-1)
                nonlinear = modified_p @ value + scale * (modified_p[..., BULK] @ value_change) - output
                fields = {
                    "j": j, "rank": rank, "mode": mode, "seed_index": seed, "scale": scale,
                    "stationary_key": stationary_key, "stationary_value": stationary_val,
                    "diag_key": diag_key, "diag_value": diag_val, "diag_cross_kv": diag_cross,
                    "exact_key": linear_key.square().sum((-2, -1)),
                    "exact_value": linear_val.square().sum((-2, -1)),
                    "exact_joint": linear.square().sum((-2, -1)),
                    "cross_kv": 2 * (linear_key * linear_val).sum((-2, -1)),
                    "nonlinear": nonlinear.square().sum((-2, -1)) / scale**2,
                    "taylor_remainder": (nonlinear / scale - linear).square().sum((-2, -1)),
                    "output_energy": output.square().sum((-2, -1)),
                }
                yield {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in fields.items()}


@torch.inference_mode()
def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    report(phase="calibrate", step=0, of=4)
    bases = fit()
    rng = torch.Generator().manual_seed(62701)
    report(phase="audit", step=0, of=4)
    with (OUT / "audit.jsonl").open("x") as f:
        for j in range(4):
            trace = load("validation", j)
            for record in audit(trace, bases, j, rng):
                f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            report(step=j + 1)


if __name__ == "__main__":
    main()
