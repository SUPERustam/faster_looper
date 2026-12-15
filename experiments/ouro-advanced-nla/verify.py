"""Recompute the archived comparisons with Python 3 and NumPy, without model weights.

Run in this directory or pass no arguments from elsewhere. Normal verification
does not edit files. Use the paired raw data, irrespective of display rounding.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics as stat
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "ouro-nla"
JOBS = HERE / "jobs"
MODES = ("native", "reusable", "projected", "witness")
CASES = ((1, 512), (1, 8192), (4, 512))


def read(p):
    return json.loads(p.read_text())


def table(p):
    with p.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def close(x, y):
    if not np.allclose(x, y, rtol=2e-10, atol=1e-11):
        raise ValueError(f"{x} differs from {y}")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def interval(x):
    a = np.array(x, dtype=float)
    dist = np.random.default_rng(217).choice(a, (20000, len(a)))
    return [np.median(a), *np.quantile(np.median(dist, axis=1), [.025, .975])]


def verify_metadata():
    rows = table(HERE / "experiments.csv")
    inputs = read(HERE / "inputs.json")
    require(len(inputs["files"]) == 12, "Checkpoint and split digests")
    require(len(inputs["baseline"]) == 6, "Baseline digests")
    failed = {r["run"] for r in rows if r["status"] == "failed"}
    require(failed == {r["retry_of"] for r in rows if r["retry_of"]}, "Unresolved retries")
    require(set(r["run"] for r in rows) == {p.name for p in JOBS.iterdir() if p.is_dir()}, "Job index")
    chosen = {}
    seen = set()
    for r in rows:
        path = JOBS / r["run"]
        rec = read(path / "measurement.json")
        cfg = rec["config"]
        for key in ("run", "status", "key"):
            require(r[key] == rec[key], key)
        require(rec["commit"] == r["implementation_commit"], "Commit")
        require(cfg == json.loads(r["configuration"]), "Configuration")
        require(rec["control"] == json.loads(r["controls"]) and rec["control"], "Control")
        require(cfg["model"] == inputs["model"] and cfg["dataset"] == inputs["dataset"], "Pin")
        require(rec["base"] == inputs["published"] and cfg["method"] == r["method"], "Provenance")
        canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
        require(hashlib.sha256(canonical.encode()).hexdigest() == r["key"], "Reservation key")
        if rec["status"] == "failed":
            require(not (path / "result.json").exists(), "Failure contributed a result")
            continue
        require(rec["status"] == "complete", "Unfinished run")
        require(r["key"] not in seen and r["method"] not in chosen, "Duplicate completed run")
        seen.add(r["key"])
        if "candidate_sha256" in rec:
            require(rec["candidate_sha256"] == inputs["projected_and_full_width_sha256"], "Decoder drift")
        if rec["retry_of"]:
            old = read(JOBS / rec["retry_of"] / "measurement.json")
            require(old["key"] == rec["key"] and old["status"] == "failed", "Invalid retry")
        chosen[r["method"]] = (path, rec, read(path / "result.json"))
    print(f"{len(chosen)} completed measurements and {len(failed)} pre-measurement failures")
    return chosen


def same_ids(group, size):
    require(len({x["generated_sha256"] for x in group}) == 1, "Greedy output changed")
    require(all(x["generated_ids"] == size for x in group), "Generation length")
    require(all(len(x["generated_sha256"]) == 64 for x in group), "Incomplete digest")


def verify_timing(path, rec, case, rows, uninterrupted, csv_rows):
    b, c = case["batch"], case["context"]
    cfg = rec["config"]
    modes = case["methods"]
    n = cfg["steps"]
    series = "uninterrupted" if uninterrupted else "methods"
    ids = b * n
    repeats = cfg["requests" if uninterrupted else "repeats"]
    raw = [r for r in rows if r["batch"] == b and r["context"] == c]
    samples = {(r["repeat"], r["mode"]): r for r in raw}
    start = 0 if uninterrupted else -1
    require(len(samples) == len(raw) == (repeats - start) * len(modes), "Pair count")
    for i in range(start, repeats):
        group = [samples[i, k] for k in modes]
        same_ids(group, ids)
        require(sorted(r["order"] for r in group) == list(range(len(modes))), "Order")
        if i >= 0 and i % 2:
            require(all(samples[i,k]["order"] + samples[i-1,k]["order"] == len(modes)-1
                        for k in modes), "Unbalanced order")
        for r in group:
            require(r["fallbacks"] == 0, "Fallback requires investigation")
            if not uninterrupted:
                close(r["request_ms"], r["ms"] * n + r["prefill_ms"])
            if uninterrupted or i >= 0:
                subtract = sum(y for k, y in case["resident_extra_mib"].items() if k != r["mode"])
                close(r["raw_peak_mib"] - subtract, r["peak_mib"])
    for k in modes:
        stats = case[series][k]
        src = [samples[i,k] for i in range(repeats)]
        require(stats["ids"] == ids * repeats and stats["mismatch"] == 0, "ID accounting")
        require(stats["fallbacks"] == 0, "Unexpected fallback")
        close(stats["peak_mib"], max(r["peak_mib"] for r in src))
        field = "request_ms" if uninterrupted else "ms"
        for col in (["request_ms"] if uninterrupted else ["ms", "request_ms", "prefill_ms"]):
            close(interval([r[col] for r in src]), stats[col])
        for control, value in stats["saving"].items():
            close(interval([100 * (1 - r[field] / samples[i,control][field])
                            for i, r in enumerate(src)]), value)
            if not uninterrupted:
                close(interval([100 * (1 - r["request_ms"] / samples[i,control]["request_ms"])
                                for i, r in enumerate(src)]), stats["total_saving"][control])
        row = csv_rows[path.name, b, c, k]
        if uninterrupted:
            close(float(row["uninterrupted_request_ms"]), stats[field][0])
            close([float(row[q]) for q in ["request_saving_pct","request_low","request_high"]],
                  stats["saving"]["reusable"])
        else:
            require(stats["cold_mismatch"] == 0, "First request")
            close(stats["cold_request_ms"], samples[-1,k]["request_ms"])
            close(stats["cold_peak_mib"], samples[-1,k]["peak_mib"])
            close(stats["tokens_s"], b * 1000 / stats["ms"][0])
            close(float(row["decode_ms"]), stats[field][0])
            close(float(row["peak_mib"]), stats["peak_mib"])
            close([float(row[q]) for q in ["vs_reusable_pct","low","high"]], stats["saving"]["reusable"])
            close([float(row[q]) for q in ["vs_native_pct","native_low","native_high"]], stats["saving"]["native"])
    return ids * (repeats-start)


def verify_controls(path, meta, result):
    raw = read(path / "trios.json")
    for c in result["controls"]:
        rows = [r for r in raw if (r["batch"],r["context"]) == (c["batch"],c["context"])]
        require(len(rows) == meta["config"]["repeats"], "Control repetitions")
        for i, r in enumerate(rows):
            require(i == r["repeat"], "Trial index")
            if i % 2:
                require(rows[i-1]["order"][::-1] == r["order"], "Control order")
            same_ids(list(r["samples"].values()), r["batch"] * meta["config"]["steps"])
        for name, pair in c["estimates"].items():
            a, b = name.split("_vs_")
            for key, value in pair.items():
                close(interval([100 * (1 - r["samples"][a][key] / r["samples"][b][key])
                                for r in rows]), value)


def verify_article_summaries(path, cfg, result):
    hashes = None
    for case in result["cases"]:
        b, c, count, n = [case[x] for x in ("batch","context","articles","steps")]
        raw = read(path / f"articles_{b}_{c}.json")
        if hashes is None:
            hashes = raw["sha"]
        require(raw["sha"] == hashes and len(set(hashes)) == count, "Article identity")
        ref = np.asarray(raw["scores"]["native"])
        require(ref.shape == (count, 3), "Article vector")
        for name, z in case["scores"].items():
            a = np.asarray(raw["scores"][name])
            close(a, ref)
            close(np.exp(a[:,0].mean()), z["ppl"])
            close(a[:,1].mean(), z["accuracy"])
            close(a[:,2].mean(), z["agreement"])
            require(z["agreement"] == 1 and z["max_kv"] == z["max_logit"] == 0, "Exactness")
            close(z["nll_ci"] + z["acc_ci"], [0] * 4)
            if name != "native":
                require(z["min_guard"] > 256, "Separation check")
        if cfg["method"] == "projected_pilot_score" and OLD.exists():
            pilot = {r["article"]:r for r in table(OLD / "pilot-reference.csv") if r["method"]=="dense4"}
            require(set(pilot) == set(hashes), "Pilot identity")
            for key, a in zip(hashes, ref):
                close(n * a[0], float(pilot[key]["nll"]))
                close(n * a[1], int(pilot[key]["correct"]))
    return set(hashes)


def verify_screens(path, result):
    rows = read(path / "articles.json")
    for name, entry in result["validation"].items():
        x = np.asarray(rows[name])
        ref = np.asarray(rows["dense4"])
        require(x.shape == (32,3), "Screen rows")
        close(np.exp(x[:,0].mean()), entry["ppl"])
        close(x[:,1:].mean(axis=0), [entry["accuracy"],entry["agreement"]])
        for i, key in enumerate(("nll_ci","acc_gap_ci")):
            z = x[:,i] - ref[:,i]
            q = np.random.default_rng(42).choice(z,(10000,len(z))).mean(axis=1)
            close(np.quantile(q, [.025,.975]),entry[key])


def verify_startup(measurement):
    p, meta, result = measurement
    raw = read(p / "startup.json")
    require(result["processes"] == meta["distinct_exclusive_processes"] == len(raw) == 48, "Cold process count")
    for case in result["cases"]:
        b, c = case["batch"], case["context"]
        group = [s for s in raw if (s["batch"], s["context"]) == (b, c)]
        for rep in range(4):
            matched = [s for s in group if s["repeat"] == rep]
            require(set(r["mode"] for r in matched) == set(MODES), "Startup pair")
            same_ids(matched, b * meta["config"]["steps"])
        for k in MODES:
            arms = [s for s in group if s["mode"] == k]
            require(sorted(r["order"] for r in arms) == list(range(4)), "Cold ordering")
            ctrl = [s for s in group if s["mode"] == "reusable"]
            q = case["startup"][k]
            for field in ("first", "next"):
                values = [s[field+"_ms"] for s in arms]
                close(values, q[field+"_ms"])
                close(stat.median(values), q[field+"_median_ms"])
                close(max(r[field+"_peak_mib"] for r in arms),q[field+"_peak_mib"])
            close(stat.median(a["first_ms"] - z["first_ms"] for a,z in zip(arms,ctrl)),q["vs_reusable_ms"])
            require(q["fallback"] == 0, "Startup fallback")


def stream_results(chosen):
    """Check all aligned windows, primary text mask, per-article totals and paired uncertainty."""
    meta = read(HERE / "test-stream.json")
    docs = meta["docs"]
    total = meta["total"]
    tasks = meta["tasks"]
    require(len(docs) == 62 and total == 302011 and len(tasks) == 75, "Stream dimensions")
    counts = np.zeros(len(docs), dtype=np.int64)
    stats = {k:np.zeros((len(docs),3), dtype=np.float64) for k in MODES}
    vocab = {k:0 for k in MODES[1:]}
    all_groups = {}
    for shard in range(4):
        p, cfg, result = chosen[f"test_stream_{shard}"]
        require(cfg["config"]["stream_sha256"] == meta["sha256"], "Stream hash")
        require(cfg["card"] == shard and result["shard"] == shard, "Physical card")
        if shard == 0:
            require(not any(read(p / "overlap.json").values()), "Prior group comparison")
        groups = read(p / "groups.json")
        require(len(groups) == result["groups"], "Local group count")
        for g in groups:
            key = g["group"]
            require(key % 4 == shard and key not in all_groups, "Overlap")
            all_groups[key] = g
        require(sum(x["labels"] for x in groups) == result["text_targets"], "Shard labels")
        require(sum(x["last"] - x["first"] + 1 for x in groups) == result["targets"], "Shard positions")
        for k in MODES[1:]:
            require(result["scores"][k]["errors"] == 0, "Token mismatch")
            require(result["scores"][k]["max_abs_nll"] == 0, "NLL drift")
    require(sorted(all_groups) == list(range(len(tasks))), "Missing group")
    position = 2
    for i, t in enumerate(tasks):
        b, c, starts = t
        require([b,c] == ([1,1] if i==0 else [8,512]), "Stream batch layout")
        for first in starts:
            require(first == position, "Window gap")
            position = min(position + 512,total)
        g = all_groups[i]
        require(g["first"] == starts[0] and g["last"] == position - 1, "Group bounds")
        art = g["article"]
        idx = np.array(art["article"],dtype=int)
        require(len(set(idx)) == len(idx) and min(idx) >= 0 and max(idx) < len(docs), "Article grouping")
        require(sum(art["count"]) == g["labels"], "Text mask")
        local = np.zeros_like(counts)
        local[idx] = art["count"]
        for j, r in enumerate(docs):
            intersection = max(0, min(position, r["offset"] + r["length"]) - max(g["first"], r["offset"]))
            require(local[j] == intersection, "Misaligned article count")
        counts += local
        for k in MODES:
            row = art[k]
            triple = np.asarray([row["nll_sum"],row["correct"],row["same"]]).T
            stats[k][idx] += triple
            require(row == art["native"], "Article-level difference")
            if k != "native":
                a = g["checks"][k]
                require(a["max_logit"] == a["max_kv"] == 0 and a["min_guard"] > 256, "Drift or guard rejection")
                vocab[k] += a["logit_bits_changed"]
    require(position == total and sum(counts) == total - 2 - len(docs), "Test target count")
    require(not any(vocab.values()), "Bit comparison")
    by_doc = np.random.default_rng(998).multinomial(62, np.ones(62)/62, size=20000)
    denom = by_doc @ counts
    ref = stats["native"]
    summary = {}
    for k in MODES:
        s = stats[k]
        gap = s - ref
        nll = float(s[:,0].sum() / counts.sum())
        ppl = math.exp(nll)
        acc = float(s[:,1].sum() / counts.sum())
        def ci(v):
            return [float(x) for x in np.quantile(v,[.025,.975])]
        summary[k] = dict(ppl=ppl, mean_nll=nll, accuracy=acc, correct=int(s[:,1].sum()),
                          same=int(s[:,2].sum()), agreement=float(s[:,2].sum()/counts.sum()),
                          accuracy_gap_ci=ci(by_doc @ gap[:,1]/denom),
                          nll_gap_ci=ci(by_doc @ gap[:,0]/denom),
                          ppl_gap_ci=ci(np.exp(by_doc@s[:,0]/denom)-np.exp(by_doc@ref[:,0]/denom)),
                          accuracy_ci=ci(by_doc @ s[:,1]/denom), ppl_ci=ci(np.exp(by_doc @ s[:,0]/denom)))
    return dict(articles=len(docs), text_targets=int(counts.sum()), groups=len(tasks),
                stream_length=total, compared_positions=total-2, changed_logit_elements=vocab, scores=summary)


def order_checks(runs):
    """Report the original paired estimand with blocks of adjacent reversed orders."""
    out = []
    for method in ("isolate_H", "isolate_I", "isolated_duel", "long_replication"):
        p, meta, result = runs[method]
        for c in result["cases"]:
            b, length = c["batch"], c["context"]
            for filename, field in (("samples.json","ms"), ("requests.json","request_ms")):
                data = [z for z in read(p / filename)
                        if (z["batch"],z["context"]) == (b,length) and z["repeat"] >= 0]
                by = {(z["mode"], z["repeat"]): z for z in data}
                n = len(set(z["repeat"] for z in data))
                for base in ["reusable", "witness"]:
                    if (base, 0) not in by:
                        continue
                    v = np.array([100*(1-by["projected",i][field]/by[base,i][field]) for i in range(n)])
                    f = np.array([by["projected",i]["order"] < by[base,i]["order"] for i in range(n)])
                    require(np.all(f[::2] != f[1::2]), "Adjacent calls must reverse order")
                    block = np.random.default_rng(746).integers(0,n//2,size=(20000,n//2))
                    draws = v.reshape(-1,2)[block].reshape(-1,n)
                    lo, hi = np.quantile(np.median(draws,axis=1), [.025,.975])
                    out.append(dict(run=p.name, method=method,batch=b,context=length,quantity=field,
                                    control=base,pairs=n,faster=int((v>0).sum()),ties=int((v==0).sum()),
                                    median_pct=float(np.median(v)),block_low_pct=float(lo),block_high_pct=float(hi),
                                    before_pct=float(np.median(v[f])),after_pct=float(np.median(v[~f]))))
    return out


def verify_all(partial=False):
    runs = verify_metadata()
    hashes = read(HERE / "pilot-articles.json")
    seen = {y for key in hashes for y in hashes[key]}
    require(len(seen) == 320, "Pilot overlap")
    if OLD.exists():
        for p in (OLD / "jobs").glob("*/quality_raw.json"):
            seen.update(read(p)["sha256"])
        require(len(seen) == 544, "Historical panels")
    else:
        print("Prior branch absent. Skipping prior-panel hashes and external pilot comparison.")
    timing = {(r["run"],int(r["batch"]),int(r["context"]),r["engine"]): r
              for r in table(HERE / "timing.csv")}
    total = Counter()
    fresh = set()
    for method, (p, meta, res) in runs.items():
        cfg = meta["config"]
        if (p / "samples.json").exists():
            for case in res["cases"]:
                for uninterrupted in (False, True):
                    if uninterrupted and "uninterrupted" not in case:
                        continue
                    data = read(p / ("requests.json" if uninterrupted else "samples.json"))
                    ids = verify_timing(p, meta, case, data, uninterrupted, timing)
                    if meta["isolate"]:
                        total[method] += ids
            if meta["isolate"]:
                for f, cnt in [("samples",cfg["repeats"]+1),("requests",cfg["requests"])]:
                    require(meta[f+"_host_single_process_checks"] == cnt * len(res["cases"]), "Isolation")
        if (p / "trios.json").exists():
            verify_controls(p, meta, res)
        if (p / "articles.json").exists():
            verify_screens(p,res)
        if any(p.glob("articles_*.json")):
            used = verify_article_summaries(p,cfg,res)
            if method in ("h_quality","i_quality","j_quality"):
                require(not (used & (seen | fresh)), "Reused holdout")
                fresh.update(used)
    require(len(fresh) == 96, "Fresh article count")
    print(f"{len(fresh)} fresh articles. Isolated greedy positions per engine and run {dict(total)}")
    if all("test_stream_"+str(j) in runs for j in range(4)):
        result = stream_results(runs)
        if (HERE / "test-summary.json").exists():
            saved = read(HERE / "test-summary.json")
            for k, s in result["scores"].items():
                for field in s:
                    close(s[field],saved["scores"][k][field])
        q = result["scores"]["native"]
        print(f"Test stream {q['correct']} / {result['text_targets']} correct, PPL {q['ppl']:.9f}")
    elif not partial:
        raise ValueError("Missing full test stream")
    if not partial:
        require(set(total) == {"isolate_H","isolate_I","isolated_duel","long_replication"}, "Isolated runs")
        require(len({runs[k][1]["card"] for k in total}) == 4, "Expected four cards")
        verify_startup(runs["cold_balanced"])
        check_rows = order_checks(runs)
        stored = table(HERE / "order-checks.csv")
        require(len(stored) == len(check_rows), "Sensitivity rows")
        for a,b in zip(check_rows,stored):
            for name,val in a.items():
                if isinstance(val,str):
                    require(val==b[name], "Order identifiers")
                else:
                    close(val,float(b[name]))
        require((HERE / "test-summary.json").exists(), "Missing test aggregate")
        require(len(runs) == 35, "Incomplete campaign")
    return runs


if __name__ == "__main__":
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        require(sha(HERE / name) == value, f"Checksum mismatch in {name}")
    verify_all()
    print("All checks passed.")
