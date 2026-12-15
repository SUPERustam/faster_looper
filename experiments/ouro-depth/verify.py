"""Verify the frozen H100 tables with Python 3 and NumPy. No checkpoint needed."""

import csv
import hashlib
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SHAPES = {"1×512": "b1c512", "1×8192": "b1c8192", "4×512": "b4c512"}
ENDPOINTS = {"split": "decode", "request": "request"}


def rows(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def groups(records, *keys):
    result = defaultdict(list)
    for row in records:
        result[tuple(row[k] for k in keys)].append(row)
    return dict(result)


def index(records, *keys):
    table = groups(records, *keys)
    assert all(len(entry) == 1 for entry in table.values()), keys
    return {key: entry[0] for key, entry in table.items()}


def near(x, y):
    np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float), atol=1e-7, rtol=0)


def checksums():
    files = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert name not in files
        files.add(name)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    assert files == {f.relative_to(ROOT).as_posix() for f in (ROOT / "tables").glob("*.csv")} | {
        ".gitattributes", "README.md", "METHODS.md", "SCREENS.md", "ranking.csv", "verify.py"
    }


def validate_block(rows_, key, identities):
    version, shape, endpoint = key
    repeats = 3 if endpoint == "request" else 1
    count = 32 * repeats
    offset = 0 if repeats == 3 else 96
    assert [int(r["block"]) for r in rows_] == list(range(offset, offset + count))
    assert Counter(int(r["group"]) for r in rows_) == {i: repeats for i in range(32)}
    assert len({(r["run"], r["bootstrap_seed"], r["control"]) for r in rows_}) == 1
    batch = int(shape.split("×")[0])
    arms = {"test", "native", "reusable", rows_[0]["control"]}
    orders = [tuple(r["order"].split()) for r in rows_]
    assert len(arms) == 4 and all(len(o) == 4 and set(o) == arms for o in orders)
    for arm in arms:
        assert Counter(o.index(arm) for o in orders) == {i: count // 4 for i in range(4)}
    if repeats == 3:
        for i in range(0, 96, 24):
            assert set(orders[i:i+24]) == set(itertools.permutations(arms))
        for sub in groups(rows_, "group").values():
            assert len({r["order"] for r in sub}) == 3
    assert len({r["input_sha256"] for r in rows_}) == 32
    for r in rows_:
        assert 1 <= int(r["active_cards"]) <= 4
        assert int(r["token_count"]) == 32 * batch
        assert int(r["changed_ids"]) == int(r["fallbacks"]) == 0
        assert r["generated_sha256"] == r["native_generated_sha256"]
        pair = r["input_sha256"], r["generated_sha256"]
        assert all(len(bytes.fromhex(h)) == 32 for h in pair)
        slot = (version == "Combined fresh", shape, r["group"])
        assert identities.setdefault(slot, pair) == pair
        if version == "Fused":
            for col in ("hits", "revisions", "partial", "waves", "rows", "restores"):
                assert r["test_" + col] == r["control_" + col]
    return repeats, orders


def verify_times():
    records = rows("tables/blocks.csv")
    assert len(records) == 2688
    split = groups(records, "version", "shape", "endpoint")
    latency = index(rows("tables/latency.csv"), "variant", "shape", "endpoint", "method")
    comparisons = index(rows("tables/paired.csv"), "variant", "shape", "endpoint", "reference")
    assert (len(split), len(latency), len(comparisons)) == (42, 168, 126)
    effects, identities = {}, {}
    for key, block in split.items():
        block.sort(key=lambda r: int(r["block"]))
        repeats, orders = validate_block(block, key, identities)
        first = block[0]
        ids = np.array([int(r["group"]) for r in block])
        by_prompt = np.argsort(ids, kind="stable")
        # Draw prompt clusters once and retain every repetition within a cluster.
        rng = np.random.default_rng(int(first["bootstrap_seed"]))
        draws = rng.integers(0, 32, (20000, 32))

        def estimate(x):
            matrix = x[by_prompt].reshape(32, repeats)
            boot = np.median(matrix[draws].reshape(len(draws), -1), axis=1)
            return [np.median(x), *np.quantile(boot, [0.025, 0.975])]

        times = {}
        for arm in orders[0]:
            column = "control" if arm == first["control"] else arm
            x = np.array([float(r[column + "_ms"]) for r in block])
            assert np.isfinite(x).all() and (x > 0).all()
            times[arm] = x
            row = latency[key + (arm,)]
            assert row["run"] == first["run"]
            near(estimate(x), [row[k] for k in ("ms", "lo", "hi")])
            near(np.percentile(x, 95), row["p95_ms"])
            assert int(row["id_mismatches"]) == int(row["fallbacks"]) == 0
            assert int(row["ids"]) == sum(int(r["token_count"]) for r in block)

        for arm, base in times.items():
            if arm == "test":
                continue
            row = comparisons[key + (arm,)]
            assert first["run"] == row["run"] and len(block) == int(row["blocks"])
            pct = 100 * (1 - times["test"] / base)
            near(estimate(pct), [row[k] for k in ("saving_pct", "lo_pct", "hi_pct")])
            near(np.median(base - times["test"]), row["median_saved_ms"])
            assert (pct > 0).sum() == int(row["wins"])
            med = np.median(pct[by_prompt].reshape(32, repeats), axis=1)
            assert (med > 0).sum() == int(row["prompt_wins"])
            lead = np.array([o.index("test") < o.index(arm) for o in orders])
            near([np.median(pct[lead]), np.median(pct[~lead])], [row["before_pct"], row["after_pct"]])
            loo = [np.median(pct[ids != i]) for i in range(32)]
            cycles = np.median(pct.reshape(4, 24), axis=1) if repeats == 3 else [np.median(pct)]
            for name, array in (("loo", loo), ("cycle", cycles)):
                near([min(array), max(array)], [row["min_" + name + "_pct"], row["max_" + name + "_pct"]])
            if arm == "reusable":
                effects[key] = (float(np.median(pct)), int((pct > 0).sum()))
    assert len(identities) == 128
    assert len({pair[0] for pair in identities.values()}) == 128
    return effects


def verify_ranks(effects):
    table = rows("ranking.csv")
    versions = {v for v, _, _ in effects if all((v, s, e) in effects for s in SHAPES for e in ENDPOINTS)}
    assert len(table) == len(versions) == 6 and {r["version"] for r in table} == versions
    for endpoint, label in ENDPOINTS.items():
        averages = {}
        rank = "rank" if endpoint == "split" else "request_rank"
        for r in table:
            v = r["version"]
            cells, wins = zip(*(effects[v, s, endpoint] for s in SHAPES))
            near(cells, [r[tag + "_" + label + "_saved_pct"] for tag in SHAPES.values()])
            assert sum(wins) == int(r[label + "_pair_wins"])
            averages[v] = np.mean(cells)
            near(averages[v], r["mean_" + label + "_saved_pct"])
        best = sorted(versions, key=averages.get, reverse=True)
        assert [int(r[rank]) for r in table] == [best.index(r["version"]) + 1 for r in table]
        if rank == "rank":
            assert best == [r["version"] for r in table]
        print(label.capitalize(), "from highest to lowest savings")
        print("  " + ", ".join(f"{v} {averages[v]:.2f}%" for v in best))
    return versions


def verify_quality(versions):
    scored = groups(rows("tables/score-groups.csv"), "version", "shape")
    panel = index(rows("tables/quality.csv"), "version", "shape")
    assert set(panel) == set(scored) == set(itertools.product(versions, SHAPES))
    articles = {}
    for key, q in panel.items():
        b = int(q["shape"].split("×")[0])
        batch = scored[key]
        assert [int(r["first_row"]) for r in batch] == list(range(0, 32, b))
        assert sum(int(r["targets"]) for r in batch) == int(q["targets"]) == 1024
        assert sum(int(r["greedy_ids"]) for r in batch) == int(q["greedy_ids"]) == 256
        assert sum(int(r["test_articles"]) for r in batch) == {"A": 32, "B": 29}[q["panel"]]
        for r in batch:
            assert r["panel"] == q["panel"] and r["run"] == q["run"]
            slot = (q["panel"], b, int(r["first_row"]))
            assert articles.setdefault(slot, r["article_group_sha256"]) == r["article_group_sha256"]
            assert float(r["nll"]) == float(r["native_nll"]) == float(r["reusable_nll"])
            assert int(r["targets"]) == 32 * b and float(r["guard"]) > 256
            if int(r["greedy_ids"]):
                assert int(r["greedy_ids"]) == 32 * b and float(r["greedy_guard"]) > 256
                assert int(r["greedy_replay_changes"]) == 0
        nll = sum(float(r["nll"]) * int(r["targets"]) for r in batch) / 1024
        near([nll, nll, math.exp(nll)], [q["nll"], q["native_nll"], q["perplexity"]])
        near(min(float(r["guard"]) for r in batch), q["min_guard"])
        for field in ("teacher_top1_changes", "teacher_logit_changes", "teacher_kv_changes",
                      "greedy_id_changes", "greedy_logit_changes", "greedy_kv_changes"):
            assert sum(int(r[field] or 0) for r in batch) == int(q[field]) == 0
        assert float(q["max_abs_nll_change"]) == 0
        assert int(q["unforced_fallbacks"]) == int(q["forced_mismatches"]) == 0
        assert int(q["forced_fallbacks"]) == 1
    assert len(set(articles.values())) == 80
    stress = index(rows("tables/stress.csv"), "version")
    assert len(stress) == 4
    for r in stress.values():
        assert all(int(r[k]) == 0 for k in ("changed", "logit_words", "kv_words", "fallback_errors"))
    lead = stress[("Fused",)]
    assert [int(lead[k]) for k in ("requests", "ids", "rejected")] == [105, 6720, 42]


def verify_inventory(versions):
    runs = index(rows("tables/run-index.csv"), "run")
    assert Counter(r["status"] for r in runs.values()) == {"done": 111, "failed": 10}
    for path in (ROOT / "tables").glob("*.csv"):
        if path.name != "run-index.csv":
            assert all(runs[(r["run"],)]["status"] == "done" for r in rows(path))
    screens = rows("tables/screens.csv")
    assert len(screens) == 46
    previous = math.inf
    for i, r in enumerate(screens, 1):
        assert r["rank"] == runs[(r["run"],)]["screen_rank"]
        if i > 40:
            assert not r["rank"] and not r["mean_decode_pct"] and r["status"] != "Screen only"
            continue
        assert int(r["rank"]) == i and r["status"] == "Screen only"
        for label in ENDPOINTS.values():
            values = [float(r[t + "_" + label + "_pct"]) for t in SHAPES.values()]
            near(np.mean(values), r["mean_" + label + "_pct"])
        current = float(r["mean_decode_pct"])
        assert previous >= current
        previous = current
    checks = index(rows("tables/draft-checks.csv"), "family", "schedule", "shape")
    assert len(checks) == 36
    for r in checks.values():
        assert int(r["raw_sweeps"]) - int(r["selected_sweeps"]) == int(r["sweeps_saved"])
    polynomial = rows("tables/polynomial-screen.csv")
    assert len(polynomial) == 24
    for r in polynomial:
        ref = checks[r["family"], r["scheduler"], r["shape"]]
        assert r["check_base"] == ref["raw_sweeps"] and r["check_selected"] == ref["selected_sweeps"]
    memory = groups(rows("tables/startup-memory.csv"), "version")
    assert {v for v, in memory} == versions | {"Native", "Reusable", "Serial"}
    for series in memory.values():
        assert len(series) == 9
        for key in ("cycle", "order"):
            assert {(r["shape"], int(r[key])) for r in series} == set(itertools.product(SHAPES, (1, 2, 3)))
        peak = max(float(r["peak_including_build_mib"]) for r in series)
        for r in series:
            near(peak, r["process_max_allocated_mib"])
            assert 0 < float(r["warm_peak_allocated_mib"]) <= float(r["peak_including_build_mib"])
            assert float(r["fallbacks"]) == 0


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks are enabled.")
    checksums()
    result = verify_ranks(verify_times())
    verify_quality(result)
    verify_inventory(result)
    print("Verified 2,688 blocks, 126 paired comparisons, 18 score summaries, 81 builds and 121 run entries.")
