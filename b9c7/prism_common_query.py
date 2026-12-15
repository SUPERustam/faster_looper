"""B9C7 GPU 2 common-query screen for sparse late-pass KV corrections."""
import json
import math
import os
from pathlib import Path

import torch

DIM = 128
START_EXACT = 8
END_EXACT = 56
FRACTIONS = (0.0625, 0.125)
METHODS = ("diagonal", "unsigned", "common", "shifted", "split_queries")


def emit(**fields):
    print("::orx:: " + json.dumps(fields, allow_nan=False), flush=True)


def load_trace(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def choose_proxies(train):
    queries = torch.stack([t["q"][:, 1:, 0].float() for t in train])
    center = queries.mean(dim=0)
    nearest = (queries - center).square().sum(dim=-1).argmin(dim=0)
    index = nearest[None, ..., None].expand(1, *nearest.shape, DIM)
    proxies = queries.gather(0, index).squeeze(0)
    weights = torch.cat([t["slots"] for t in train], dim=0)[:, 1:].ge(0).sum(dim=0).float()
    return proxies, weights / weights.sum()


def bf16(x):
    return x.to(torch.bfloat16).float()


def factor_panel(rows, weights):
    shared = torch.zeros_like(rows[:, 0])
    for stage in range(rows.shape[1]):
        shared.add_(rows[:, stage] * weights[:, stage, None, None])
    shared = bf16(shared)
    return shared, shared[:, None] * weights[..., None, None]


def proxy_scores(query, scaled_query, k, v, panel_k, approx_v, fixed, weights):
    # Shapes are [head, compressed pass, row] for masses and [head, pass, row, dim] for values.
    raw = torch.matmul(k, query.unsqueeze(-1)).squeeze(-1) / math.sqrt(DIM)
    shared = torch.matmul(panel_k[:, None], scaled_query.unsqueeze(-1)).squeeze(-1) / math.sqrt(DIM)
    compressed = torch.where(fixed, raw, shared)
    baseline_v = torch.where(fixed[:, None], v, approx_v)
    shift = torch.maximum(raw.amax(dim=-1, keepdim=True), compressed.amax(dim=-1, keepdim=True))
    a = (compressed - shift).exp()
    b = (raw - shift).exp()
    y = torch.matmul((a / a.sum(dim=-1, keepdim=True)).unsqueeze(-2), baseline_v)

    # Sum all other rows directly so a dominant replaced row cannot cancel the denominator.
    before = torch.nn.functional.pad(a.cumsum(-1)[..., :-1], (1, 0))
    after = torch.nn.functional.pad(a.flip(-1).cumsum(-1).flip(-1)[..., 1:], (0, 1))
    correction = (b[..., None] * (v - y) - a[..., None] * (baseline_v - y))
    correction.div_((before + after + b).unsqueeze(-1))

    magnitude = correction.square().sum(dim=-1)
    return (magnitude * weights[:, None]).sum(dim=1)


def bounded_gate(logits):
    # Geometric-mean attention mass, up to a row-independent normalization.
    eligible = logits[..., START_EXACT:-END_EXACT]
    centered = logits - eligible.mean(dim=-1, keepdim=True)
    return (2 * centered).clamp(-math.log(2), math.log(2)).exp()


def pack(rows, shared, order, exact_count, n):
    head_count, stages, _, dim = rows.shape
    exact_idx = order[:, None, :exact_count, None].expand(head_count, stages, exact_count, dim)
    exact = rows[:, :, :n].gather(2, exact_idx).bfloat16()
    generated = rows[:, :, n:].bfloat16()
    private = torch.cat((exact, generated), dim=2)
    common_idx = order[:, exact_count:, None].expand(head_count, n - exact_count, dim)
    common = shared.gather(1, common_idx).bfloat16()
    return private, common


def packed_output(q, order, k, v, shared_k, shared_v, key_weight, value_weight, n, exact_count):
    k_private, k_common = pack(k, shared_k, order, exact_count, n)
    v_private, v_common = pack(v, shared_v, order, exact_count, n)
    private = q @ k_private.float().mT / math.sqrt(DIM)
    shared_q = bf16(q * key_weight[..., None, None])
    common = shared_q @ k_common[:, None].float().mT / math.sqrt(DIM)
    # Exact prompt rows are all visible. Generated rows use the original causal order.
    decode_rows = q.shape[-2]
    causal = torch.arange(decode_rows, device=q.device).unsqueeze(-1)
    private[..., exact_count:].masked_fill_(causal < causal.T, -torch.inf)
    mass = torch.cat((private, common), dim=-1).softmax(dim=-1)
    mass_private, mass_common = mass.split((private.shape[-1], common.shape[-1]), dim=-1)
    return mass_private @ v_private.float() + (mass_common @ v_common[:, None].float()) * value_weight[..., None, None]


def residual_scores(k, v, approx_k, approx_v, q2):
    return (
        ((k - approx_k).square() * q2[..., None, :]).sum(dim=-1)
        + (v - approx_v).square().sum(dim=-1) * (100 / DIM)
    )


def measure(trace, train_proxies, stage_weights, basis, device):
    n = trace["prompt"].shape[-1]
    dtype = torch.float32
    head_ids = trace["heads"]
    layers = torch.arange(head_ids.shape[0]).repeat_interleave(head_ids.shape[1])
    physical_heads = head_ids.flatten()
    head_count = len(physical_heads)
    assert head_count == trace["q"].shape[0]
    wk, wv = basis["w"][:, layers, physical_heads].to(device)
    q2 = basis["q2"][layers, physical_heads, 1:].to(device)
    fixed = torch.arange(n, device=device)
    fixed = (fixed < START_EXACT) | (fixed >= n - END_EXACT)
    exact_sizes = [START_EXACT + END_EXACT + round((n - START_EXACT - END_EXACT) * f / 16) * 16 for f in FRACTIONS]
    chunks = {(f, method): [] for f in FRACTIONS for method in METHODS}
    overlaps = {(f, method): [] for f in FRACTIONS for method in METHODS[1:]}
    all_den = []
    for sl in torch.arange(head_count).split(4):
        k, v, q, y = [trace[name][sl].to(device=device, dtype=dtype) for name in ("k", "v", "q", "y")]
        native_k, native_v = k[:, 1:, :n], v[:, 1:, :n]
        shared_k, approx_k = factor_panel(native_k, wk[sl])
        shared_v, approx_v = factor_panel(native_v, wv[sl])
        proxy = train_proxies[sl]
        scaled = bf16(proxy * wk[sl, ..., None])
        unsigned = proxy_scores(proxy, scaled, native_k, native_v, shared_k, approx_v, fixed, stage_weights)
        residual = residual_scores(native_k, native_v, approx_k, approx_v, q2[sl])
        diagonal = residual.amax(dim=1)
        query_mean = (scaled * stage_weights[:, None]).sum(dim=1)
        logits = torch.matmul(shared_k, query_mean.unsqueeze(-1)).squeeze(-1) / math.sqrt(DIM)
        gate = bounded_gate(logits)
        common = diagonal * gate
        shifted = gate.clone()
        shifted[..., START_EXACT:-END_EXACT] = gate[..., START_EXACT:-END_EXACT].roll(29, dims=-1)
        # Compare with the same bounded gate evaluated separately for each recurrent pass.
        logits_by_pass = torch.matmul(shared_k[:, None], scaled.unsqueeze(-1)).squeeze(-1) / math.sqrt(DIM)
        split_queries = (residual * bounded_gate(logits_by_pass)).amax(dim=1)
        scores = (diagonal, unsigned, common, diagonal * shifted, split_queries)
        orders = {
            label: logits.masked_fill(fixed, torch.inf).argsort(dim=-1, descending=True, stable=True)
            for label, logits in zip(METHODS, scores)
        }
        for f, exact_count in zip(FRACTIONS, exact_sizes):
            seen = torch.zeros_like(diagonal, dtype=torch.bool)
            seen.scatter_(1, orders["diagonal"][:, :exact_count], True)
            for method, order in orders.items():
                pred = packed_output(
                    q[:, 1:], order, k[:, 1:], v[:, 1:], shared_k, shared_v,
                    wk[sl], wv[sl], n, exact_count,
                )
                chunks[f, method].append((pred - y[:, 1:]).square().sum(dim=-1).cpu())
                if method != "diagonal":
                    matches = seen.gather(1, order[:, :exact_count]).sum(dim=-1) - START_EXACT - END_EXACT
                    overlaps[f, method].append(matches.cpu())
        all_den.append(y.square().sum(dim=-1).cpu())

    # Pass 1 remains protected. Whole-request normalization includes its native output energy.
    den = torch.cat(all_den)
    by_pass_den = den.sum(dim=(0, 2))
    results = []
    contractions = {"diagonal": 0, "unsigned": 9, "common": 1, "shifted": 1, "split_queries": 3}
    for f, exact_count in zip(FRACTIONS, exact_sizes):
        for method in METHODS:
            err = torch.cat(chunks[f, method])
            by_pass_err = err.sum(dim=(0, 2))
            per_head = (err.sum(dim=(1, 2)) / den[:, 1:].sum(dim=(1, 2))).sqrt()
            optional_rows = exact_count - START_EXACT - END_EXACT
            results.append({
                "fraction": f, "method": method, "exact_count": exact_count,
                "sq_error": float(by_pass_err.sum()), "sq_reference": float(by_pass_den.sum()),
                "rrmse": float((by_pass_err.sum() / by_pass_den.sum()).sqrt()),
                "pass_rrmse": (by_pass_err / by_pass_den[1:]).sqrt().tolist(),
                "p95_head_rrmse": float(per_head.quantile(0.95)),
                "worst_head_rrmse": float(per_head.max()),
                "diagonal_optional_overlap": (
                    float(torch.cat(overlaps[f, method]).float().mean() / optional_rows)
                    if method != "diagonal" else 1.0
                ),
                "packed_prefix_bytes": head_count * 4 * DIM * (n + 3 * exact_count + n - exact_count),
                "packed_generated_bytes": head_count * 4 * DIM * 4 * q.shape[-2],
                "pack_order_index_bytes": head_count * n * 8,
                "sort_rows_per_head": n,
                "score_proxy_dot_fma_per_head": contractions[method] * n * DIM,
            })
    return results


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2" and torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    base, out = (Path(os.environ[name]) for name in ("BASE", "OUT"))
    paths = sorted((base / "traces").glob("train*_0.pt"))
    validation = sorted((base / "traces").glob("validation*_0.pt"))
    assert len(paths) == len(validation) == 4
    emit(phase="setup", step=0, of=1)
    train = [load_trace(path) for path in paths]
    heads = train[0]["heads"]
    assert all(t["prompt"].shape[-1] == 8192 and torch.equal(t["heads"], heads) for t in train)
    proxies, weights = [t.to(device) for t in choose_proxies(train)]
    del train
    fit = load_trace(base / "fit" / "basis.pt")
    eig = torch.linalg.eigh(fit["g"][..., 1:, 1:])[1][..., -1].float()
    basis = {"w": eig * eig.sum(dim=-1, keepdim=True).sign(), "q2": fit["q2"]}
    emit(phase="setup", step=1, of=1)
    emit(phase="validation", step=0, of=len(validation))
    by_request = []
    with (out / "requests.jsonl").open("x") as output:
        for index, path in enumerate(validation, 1):
            trace = load_trace(path)
            assert trace["prompt"].shape[-1] == 8192 and torch.equal(trace["heads"], heads)
            rows = measure(trace, proxies, weights, basis, device)
            by_request.append(rows)
            for row in rows:
                output.write(json.dumps({"trace": path.name, **row}, allow_nan=False) + "\n")
            output.flush()
            scores = {row["method"] + "_rrmse": row["rrmse"] for row in rows if row["fraction"] == 0.125}
            emit(phase="validation", step=index, of=len(validation), m=scores)

    pooled = []
    for columns in zip(*by_request):
        first = columns[0]
        error = sum(row["sq_error"] for row in columns)
        reference = sum(row["sq_reference"] for row in columns)
        pooled.append({
            "fraction": first["fraction"], "method": first["method"],
            "pooled_rrmse": math.sqrt(error / reference),
            "worst_request_rrmse": max(row["rrmse"] for row in columns),
            "packed_prefix_bytes": first["packed_prefix_bytes"],
        })
    for fraction in FRACTIONS:
        group = {row["method"]: row for row in pooled if row["fraction"] == fraction}
        common, diagonal = group["common"], group["diagonal"]
        gain = 1 - common["pooled_rrmse"] / diagonal["pooled_rrmse"]
        paired = [
            {row["method"]: row["rrmse"] for row in request if row["fraction"] == fraction}
            for request in by_request
        ]
        worst = max(row["common"] - row["diagonal"] for row in paired)
        shifted_win = common["pooled_rrmse"] < group["shifted"]["pooled_rrmse"]
        common.update(
            relative_improvement=gain, worst_request_regression=worst,
            beats_shifted=shifted_win,
            passes_threshold=(gain >= .05 and worst <= .005 and shifted_win),
        )
    (out / "summary.json").write_text(json.dumps(pooled, indent=2, allow_nan=False) + "\n")
    print("SUMMARY", json.dumps(pooled, allow_nan=False), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
