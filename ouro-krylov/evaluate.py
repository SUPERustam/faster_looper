"""Aggregate stored measurements without loading model weights or running CUDA."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np


def write(out, name, data):
    tmp = out / (name + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(out / name)


KS = (1, 2, 4, 8, 16, 32)


def read(path):
    return json.loads(path.read_text())


def csv_out(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def candidates(out, stage):
    data = [r for f in sorted(out.glob(stage + "-[0-9][0-9].json")) for r in read(f)]
    by = {(r["doc_id"], r["choice"]): r for r in data}
    docs = read(out / (stage + "-prompts.json"))
    assert len(by) == len(data) == 2 * len(docs) and all(
        (r["doc_id"], c) in by for r in docs for c in (0, 1)
    )
    write(
        out,
        stage + "-dimensions.json",
        {
            "candidate_histogram": dict(Counter(r["dim"] for r in data)),
            "prefix_histogram": dict(Counter(d for r in data for d in r["prefix_dims"])),
        },
    )
    return by, docs


def fit(out):
    by, _ = candidates(out, "fit")
    num = np.sum([r["numerator"] for r in by.values()], axis=0)
    den = np.sum([r["denominator"] for r in by.values()], axis=0)
    c = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    assert c.shape == (32,) and np.all(np.isfinite(c))
    write(out, "weights.json", c.tolist())
    print("Fitted coefficients from", len(by), "candidates", flush=True)


def timings(out):
    runs = [r for f in sorted(out.glob("timing-[0-9].json")) for r in read(f)]
    latency = {}
    for key in ["native2", "native4", *map(str, KS)]:
        vals = [r["ms"] for r in runs if r["method"] == key]
        assert len(vals) == 12 and min(vals) > 0
        latency[key] = median(vals)
    return latency


def quality(out, stage):
    by, docs = candidates(out, stage)
    outputs = []
    for d in docs:
        i, g = d["doc_id"], d["gold"]
        row = {"doc_id": i, "gold": g}
        for key in ["native2", "native4", *map(str, KS)]:
            s = [by[i, c][key] for c in (0, 1)]
            row.update(
                {
                    key + "_score0": s[0],
                    key + "_score1": s[1],
                    key + "_margin": s[g] - s[1 - g],
                    key + "_correct": int(s[1] > s[0]) == g,
                }
            )
        outputs.append(row)
    csv_out(out / (stage + "-questions.csv"), outputs)
    latency = timings(out)
    results = []
    for key in latency:
        correct = sum(r[key + "_correct"] for r in outputs)
        record = {
            "method": key,
            "correct": correct,
            "n": len(outputs),
            "accuracy": correct / len(outputs),
            "latency_ms": latency[key],
        }
        for comp in ("native2", "native4"):
            gain = sum(r[key + "_correct"] and not r[comp + "_correct"] for r in outputs)
            loss = sum(not r[key + "_correct"] and r[comp + "_correct"] for r in outputs)
            record[comp + "_gains"] = gain
            record[comp + "_losses"] = loss
        results.append(record)
    csv_out(out / (stage + "-metrics.csv"), results)
    return results, outputs


def freeze(out):
    assert not list(out.glob("validation-[0-9][0-9].json"))
    rows, _ = quality(out, "dev")
    k = int(
        max(
            (r for r in rows if r["method"].isnumeric()),
            key=lambda r: (r["correct"], -r["latency_ms"], -int(r["method"])),
        )["method"]
    )
    write(
        out,
        "frozen.json",
        {
            "selected_k": k,
            "coefficients": read(out / "weights.json"),
            "selection_rule": read(out / "protocol.json")["selection"],
            "dev_results": rows,
            "protocol_sha256": hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest(),
        },
    )
    print("Frozen k =", k, flush=True)
    for r in rows:
        print(r, flush=True)


def finalize(out, ref):
    frozen = read(out / "frozen.json")
    assert frozen["coefficients"] == read(out / "weights.json")
    rows, outputs = quality(out, "validation")
    old = {r["doc_id"]: r for r in read(ref / "reference.json")}
    for r in outputs:
        for d in (2, 4):
            assert [r[f"native{d}_score{c}"] for c in (0, 1)] == old[r["doc_id"]]["scores"][str(d)]

    selected = next(r for r in rows if r["method"] == str(frozen["selected_k"]))
    print("H2 selected result", selected)


def report_h3(root, out):
    calibration = set(read(root / "calibration_questions.json"))
    gold = {
        r["doc_id"]: r["gold"]
        for r in read(root / "reference.json")
        if r["doc_id"] not in calibration
    }
    records = [r for f in sorted(out.glob("recent-[0-9][0-9].json")) for r in read(f)]
    by = {(r["doc_id"], r["choice"]): r for r in records}
    assert len(calibration) == 256 and len(gold) == 1011 and len(by) == len(records) == 2022
    rows = []
    for i, g in sorted(gold.items()):
        a, b = by[i, 0], by[i, 1]
        row = {"doc_id": i, "gold": g}
        for key in ("native3", "native4", "k1", "k2", "k4"):
            row[key + "_score0"] = a[key]
            row[key + "_score1"] = b[key]
            row[key + "_margin"] = (b[key] - a[key]) * (2 * g - 1)
            row[key + "_correct"] = int(b[key] > a[key]) == g
            if key.startswith("k"):
                row[key + "_energy"] = (a[key + "_energy"] + b[key + "_energy"]) / 2
        rows.append(row)
    csv_out(out / "questions.csv", rows)
    results = h3_metrics(rows, read(out / "timing.json"))
    csv_out(out / "metrics.csv", results)
    for row in results:
        print(row)


def h3_metrics(rows, times):
    results = []
    for key in ("native3", "native4", "k1", "k2", "k4"):
        samples = [r["ms"] for r in times if r["method"] == key]
        assert len(samples) == 16 and min(samples) > 0
        correct = sum(r[key + "_correct"] for r in rows)
        gains = sum(r[key + "_correct"] and not r["native4_correct"] for r in rows)
        losses = sum(not r[key + "_correct"] and r["native4_correct"] for r in rows)
        energy = mean(r[key + "_energy"] for r in rows) if key.startswith("k") else ""
        results.append(
            {
                "method": key,
                "correct": correct,
                "n": len(rows),
                "accuracy": correct / len(rows),
                "native4_gains": gains,
                "native4_losses": losses,
                "energy": energy,
                "ttft_ms": median(samples),
            }
        )
    return results


def verify_results(root):
    """Recompute each published count, margin and latency from numeric records."""

    def load_csv(path):
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    for name, split, n in [
        ("h3_to_h4", "", 1011),
        ("h2_to_h4", "dev-", 512),
        ("h2_to_h4", "validation-", 1267),
    ]:
        directory = root / name
        rows = load_csv(directory / (split + "questions.csv"))
        metrics = load_csv(directory / (split + "metrics.csv"))
        assert len(rows) == len({r["doc_id"] for r in rows}) == n
        times = (
            read(directory / "timing.json")
            if not split
            else [r for i in range(4) for r in read(directory / f"timing-{i}.json")]
        )
        keys = (
            ["native2", "native4", *map(str, KS)]
            if split
            else ["native3", "native4", "k1", "k2", "k4"]
        )
        assert [m["method"] for m in metrics] == keys
        for r in rows:
            g = int(r["gold"])
            for key in keys:
                a, b = (float(r[key + "_score" + str(c)]) for c in (0, 1))
                assert (b - a) * (2 * g - 1) == float(r[key + "_margin"])
                correct = int(b > a) == g
                assert str(correct) == r[key + "_correct"]
                r[key + "_correct"] = correct
                if key.startswith("k"):
                    r[key + "_energy"] = float(r[key + "_energy"])
        for m in metrics:
            key = m["method"]
            samples = [r["ms"] for r in times if r["method"] == key]
            assert len(samples) == (12 if split else 16)
            assert median(samples) == float(m["latency_ms" if split else "ttft_ms"])
            correct = sum(r[key + "_correct"] for r in rows)
            assert (
                correct == int(m["correct"])
                and int(m["n"]) == n
                and correct / n == float(m["accuracy"])
            )
            for base in ["native2", "native4"] if split else ["native4"]:
                assert int(m[base + "_gains"]) == sum(
                    r[key + "_correct"] and not r[base + "_correct"] for r in rows
                )
                assert int(m[base + "_losses"]) == sum(
                    not r[key + "_correct"] and r[base + "_correct"] for r in rows
                )
            if key.startswith("k"):
                assert mean(r[key + "_energy"] for r in rows) == float(m["energy"])
        if split == "dev-":
            best = max(
                metrics[2:],
                key=lambda m: (int(m["correct"]), -float(m["latency_ms"]), -int(m["method"])),
            )
            assert int(best["method"]) == read(directory / "frozen.json")["selected_k"]
        print(f"{name} {split.rstrip('-')} verified {n} questions and {len(metrics)} methods")


if __name__ == "__main__":
    verify_results(Path(__file__).parent / "results")
