"""Rebuild the Ouro-1.4B shortlist from logged measurements without a GPU."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SHAPES = ((1, 512), (1, 8192), (4, 512))
STEPS = 32
LABELS = 64

# The same short name was used by several program versions. Keep those
# versions separate. Repeated tests of the same version share a name.
NAMES = {
    ("A", "eager"): "Direct four-pass execution",
    ("A", "shared"): "Shared layer graphs",
    ("A", "cycle"): "Cyclic layer transitions",
    ("B", "cycle"): "Cyclic layer transitions",
    ("B", "bank"): "Pass-indexed KV storage",
    ("B", "compact"): "Packed projections and indexed KV",
    ("C", "compact"): "Packed projections and indexed KV",
    ("C", "static_fused"): "Fixed window with guarded KV writes",
    **{(p, "dynamic"): "Ordered RMS with true-length attention" for p in "DE"},
    **{(p, "static_fused"): "Ordered RMS with guarded attention" for p in "DE"},
    **{(p, "strong_dynamic"): "Paired RMS with true-length attention" for p in "FG"},
    **{(p, "portable"): "Reusable four-pass decoder" for p in "FG"},
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_csv(path):
    with (ROOT / path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def report(path, rows, write):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if write:
        (ROOT / path).write_text(buf.getvalue(), encoding="utf-8")
    else:
        check((ROOT / path).read_text(encoding="utf-8") == buf.getvalue(),
              f"{path} differs from the recomputed results")


def close(actual, expected, label):
    check(np.allclose(actual, expected, rtol=1e-10, atol=1e-10), label)


def interval(values):
    """Reproduce the original paired-trial bootstrap, including its seed."""
    resampled = np.random.default_rng(998).choice(values, (20000, len(values)))
    lo, hi = np.quantile(np.median(resampled, axis=1), [0.025, 0.975])
    return float(np.median(values)), float(lo), float(hi)


def check_archive():
    rows = read_csv("experiments.csv")
    check(len(set(r["run"] for r in rows)) == len(rows) == 129, "Run count")
    check(Counter(r["status"] for r in rows) ==
          {"complete": 122, "failed": 6, "cancelled": 1}, "Status counts")
    for r in rows:
        path = ROOT / r["evidence"]
        check(path.parent == ROOT / "jobs" / r["run"], "Evidence path")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"],
              f"Checksum failure in {r['run']}")
    inputs = read_json("input-digests.json")
    for path, digest in inputs.items():
        check(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest,
              f"Input checksum failure in {path}")
    return {r["run"]: r for r in rows}


def quality(panel, rid, seen):
    raw = read_json(f"jobs/{rid}/quality_raw.json")
    logged = read_json(f"jobs/{rid}/result.json")["scores"]
    hashes = raw["sha256"]
    check(len(hashes) == len(set(hashes)) == 32, f"Article count {panel}")
    check(not seen.intersection(hashes), f"Overlap on panel {panel}")
    seen.update(hashes)
    scores = raw["scores"]
    check(raw["columns"] == ["mean_nll", "accuracy", "agreement"], "Score columns")
    if panel == "pilot":
        reference = {(x["article"], x["method"]):
                     [float(x["nll"]), int(x["correct"]), int(x["agree"])]
                     for x in read_csv("pilot-reference.csv")}
        check(len(reference) == 64, "Pilot controls")
    rows = []
    for method, values in scores.items():
        a = np.array(values)
        check(a.shape == (32, 3) and np.isfinite(a).all(), "Article scores")
        ppl = math.exp(a[:, 0].mean())
        acc, agreement = a[:, 1:].mean(axis=0)
        rec = logged[method]
        close([ppl, acc, agreement], [rec["ppl"], rec["accuracy"], rec["agreement"]],
              f"Score mismatch for {panel} {method}")
        same = values == scores["dense4"]
        if panel == "pilot":
            control = "dense3" if method == "dense3" else "dense4"
            for h, row in zip(hashes, a):
                check(np.array_equal(row * LABELS, reference[h, control]), "Pilot row")
        if (panel, method) in NAMES or (panel == "pilot" and method == "portable"):
            check(same and agreement == 1, f"Article drift {panel} {method}")
            check(rec["max_abs_logits"] == rec["max_abs_kv"] == 0,
                  f"Logit or cache drift {panel} {method}")
        rows.append(dict(panel=panel, method=method, articles=len(a), labels=len(a)*LABELS,
                         ppl=f"{ppl:.10f}", accuracy_pct=f"{100*acc:.8f}",
                         agreement_pct=f"{100*agreement:.8f}", same_article_scores=same,
                         max_abs_logits=rec.get("max_abs_logits"),
                         max_abs_kv=rec.get("max_abs_kv"), run=rid))
    return rows, scores


def measure(panel, meta, source, scores):
    rid = meta["timing"]
    cfg = json.loads(source["configuration"])
    check(source["scope"] == "isolated" and int(source["GPU"]) == meta["gpu"], "GPU")
    check(cfg["source_run"] == meta["quality"] and cfg["seed"] == meta["order_seed"],
          f"Panel crosswalk {panel}")
    root = ROOT / "jobs" / rid
    result = read_json(root / "result.json")
    repeats = cfg["repeats"]
    methods = cfg["methods"]
    check(repeats == meta["repeats"] and cfg["steps"] == STEPS, "Protocol")
    check(result["isolation_checks"] == meta["single_process_checks"] ==
          len(SHAPES) * (repeats + 2), "Occupancy count")
    samples = [json.loads(line) for line in (root / "samples.jsonl").read_text().splitlines()]
    check(len(samples) == len(SHAPES) * len(methods) * (repeats + 1), "Sample count")
    cases = {(c["batch"], c["context"]): c["methods"] for c in result["cases"]}
    check(set(cases) == set(SHAPES), "Workloads")
    for b, c in SHAPES:
        data = [s for s in samples if (s["batch"], s["context"]) == (b, c)]
        orders = []
        index = {}
        for i in range(-1, repeats):
            trial = sorted((s for s in data if s["repeat"] == i), key=lambda s: s["order"])
            check([s["order"] for s in trial] == list(range(len(methods))), "Order")
            order = [s["method"] for s in trial]
            check(sorted(order) == sorted(methods), "Methods")
            if i >= 0:
                orders.append(order)
            for s in trial:
                index[s["method"], i] = s
                close(s["ms"] + s["prefill_ms"] / STEPS, s["total_ms"], "Request time")
                check(np.shape(s["ids"]) == (b, STEPS), "Output shape")
        check(all(orders[i] == orders[i+1][::-1] for i in range(0, repeats, 2)),
              f"Unbalanced order {rid}")

        def vector(name, key):
            return np.array([index[name, i][key] for i in range(repeats)])

        for name in methods:
            row = cases[b, c][name]
            title = NAMES.get((panel, name), "")
            generated = vector(name, "ids")
            differences = int(np.count_nonzero(generated != vector("dense4", "ids")))
            first = index[name, -1]
            cold_diffs = int(np.count_nonzero(
                np.asarray(first["ids"]) != index["dense4", -1]["ids"]))
            check(differences == row["mismatches"] and generated.size == row["generated"],
                  "Generated IDs")
            eligible = (name != "dense4" and scores.get(name) == scores["dense4"]
                        and differences == cold_diffs == 0)
            check(eligible == bool(title), f"Check shortlist membership for {panel} {name}")
            if title:
                check(differences == cold_diffs == 0, f"Generation drift in {title}")
                check(scores[name] == scores["dense4"], f"Missing parity in {title}")
            if "fallbacks" in row:
                check(row["fallbacks"] == vector(name, "fallbacks").sum(), "Fallbacks")
                check(cold_diffs == row["first_mismatches"], "First generation")
            ms = vector(name, "ms")
            total = vector(name, "total_ms")
            close(interval(ms), row["ms"], "Latency interval")
            close(np.median(total), row["total_ms"], "Total latency")
            close(np.median(1000 * b / ms), row["tokens_s"], "Throughput")
            close(vector(name, "peak_mib").max(), row["peak_mib"], "Adjusted allocation")
            close(vector(name, "peak_raw").max(), row["peak_raw"], "Raw allocation")
            close(first["total_ms"], row["first_total_ms"], "First use")
            gains = {}
            for ref in ("dense4", "dense3"):
                saving = 100 * (1 - ms / vector(ref, "ms"))
                mid, lo, hi = interval(saving)
                if name != ref:
                    close([mid, lo, hi], row["saving_pct"][ref], "Paired savings")
                gains.update({f"vs_{ref}_pct": round(mid, 8),
                              f"vs_{ref}_lo": round(lo, 8), f"vs_{ref}_hi": round(hi, 8)})
            inc = interval(100 * (1 - total / vector("dense4", "total_ms")))
            close(inc, row["including_prefill_pct"], "Including prefill")
            yield dict(panel=panel, gpu=meta["gpu"], batch=b, context=c, method=name,
                       ranked_method=title, trials=repeats, decode_ms=round(row["ms"][0], 8),
                       tokens_per_second=round(row["tokens_s"], 6), **gains,
                       request_ms=round(STEPS*row["total_ms"], 6),
                       request_vs_dense4_pct=round(inc[0], 8), request_lo=round(inc[1], 8),
                       request_hi=round(inc[2], 8), first_request_ms=round(STEPS*first["total_ms"], 6),
                       peak_adjusted_MiB=round(row["peak_mib"], 4),
                       peak_combined_MiB=round(row["peak_raw"], 4),
                       ids=generated.size, differences=differences, first_differences=cold_diffs,
                       fallbacks=row.get("fallbacks"), run=rid)


def rank(rows):
    by_name = defaultdict(list)
    for row in rows:
        if row["ranked_method"]:
            by_name[row["ranked_method"]].append(row)
    ranking = []
    check(len(by_name) == 10, "Expected ten eligible programs")
    for title, items in by_name.items():
        panels = sorted({r["panel"] for r in items})
        check(len(items) == 3 * len(panels), f"Incomplete timing for {title}")
        gains = {}
        for b, c in SHAPES:
            cells = [r["vs_dense4_pct"] for r in items if (r["batch"], r["context"]) == (b, c)]
            gains[f"min_{b}x{c}_pct"] = min(cells)
            gains[f"max_{b}x{c}_pct"] = max(cells)
        ranking.append(dict(method=title, panels="+".join(panels),
                            worst_pct=min(gains.values()), **gains,
                            worst_request_pct=min(r["request_vs_dense4_pct"] for r in items),
                            labels=len(panels) * 32 * LABELS, ids=sum(r["ids"] for r in items),
                            mismatches=sum(r["differences"] for r in items)))
    ranking.sort(key=lambda r: -r["worst_pct"])
    return [dict(rank=i, **r) for i, r in enumerate(ranking, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the derived CSV files")
    args = parser.parse_args()
    runs = check_archive()
    meta = read_json("panels.json")
    seen = set()
    articles, _ = quality("pilot", meta["pilot"], seen)
    timings = []
    for panel, p in meta["panels"].items():
        rows, scores = quality(panel, p["quality"], seen)
        articles.extend(rows)
        timings.extend(measure(panel, p, runs[p["timing"]], scores))
    check(len(seen) == 256, "Expected 224 distinct fresh articles plus 32 pilot articles")
    ranking = rank(timings)
    report("quality.csv", articles, args.write)
    report("timing.csv", timings, args.write)
    report("top10.csv", ranking, args.write)
    print(f"Verified {len(runs)} records, {len(seen)} articles, {len(timings)} timing cells "
          f"and {len(ranking)} ranked methods. Best worst-case saving: {ranking[0]['worst_pct']:.2f}%.")


if __name__ == "__main__":
    main()
