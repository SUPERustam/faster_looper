"""Reproduce the paired latency and quality intervals in the confirmation report."""
import csv
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent.parent / "runs/ouro-decode-f8ee713c46"
rng = np.random.default_rng(7)


def interval(values):
    return "–".join(f"{x:+.2f}%" for x in np.quantile(values, [.025, .975]))


def main():
    timing = json.loads((RUN / "timing-raw.json").read_text())
    for batch, context in [(1, 512), (1, 8192), (4, 512)]:
        grouped = {}
        for arm in ("dense", "anchor", "anchored"):
            matched = sorted((r for r in timing if (r["arm"], r["batch"], r["context"]) ==
                              (arm, batch, context)), key=lambda r: r["repeat"])
            assert [r["repeat"] for r in matched] == list(range(5))
            grouped[arm] = np.array([r["token_ms"] for r in matched])
            assert grouped[arm].shape == (5, 32)
        sample = rng.integers(5, size=(10000, 5))
        for arm in ("anchor", "anchored"):
            point = 100*(np.median(grouped[arm])/np.median(grouped["dense"])-1)
            change = np.median(grouped[arm][sample], axis=(1,2))/np.median(grouped["dense"][sample], axis=(1,2))
            print(batch, context, arm, f"{point:+.2f}%", interval(100*(change-1)))
    with (RUN / "quality-paired.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    dense = {r["article_sha256"]:float(r["mean_nll"]) for r in rows if r["arm"]=="dense"}
    assert len(dense)==32
    sample = rng.integers(32,size=(10000,32))
    for arm in ("anchor", "anchored"):
        matched = [r for r in rows if r["arm"]==arm]
        assert {r["article_sha256"] for r in matched} == set(dense) and len(matched)==32
        delta=np.array([float(r["mean_nll"])-dense[r["article_sha256"]] for r in matched])
        print(arm, f"{100*np.expm1(delta.mean()):+.2f}%", interval(100*np.expm1(delta[sample].mean(axis=1))))


if __name__ == "__main__":
    main()
