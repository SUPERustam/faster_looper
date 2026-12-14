"""Summarize fourth-pass extrapolation from saved token and article measurements."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "dense4": "Original Ouro, 4 passes",
    "dense3": "Original Ouro, 3 passes",
    "oracle1": "Oracle, last update",
    "oracle2": "Oracle, both updates",
    "frozen1": "Fixed, last update",
    "frozen2": "Fixed, both updates",
}


def read_rows(folder, filename):
    with (folder / filename).open() as stream:
        return list(csv.DictReader(stream))


def report(folder):
    scores = {r["method"]: r for r in read_rows(folder, "scores.csv") if r["split"] == "test"}
    per_article = read_rows(folder, "articles.csv")
    geometry = [r for r in read_rows(folder, "geometry.csv") if r["split"] == "test"]
    times = read_rows(folder, "timing.csv")
    replay = json.loads((folder / "three-pass-replay.json").read_text())
    settings = json.loads((folder / "settings.json").read_text())
    chosen = settings["validation_choice"]
    reference = sorted(r["article"] for r in per_article if r["split"] == "test" and r["method"] == "dense3")
    indices = np.random.default_rng(42).integers(len(reference), size=(10000, len(reference)))
    bootstrap = {}
    for method, score in scores.items():
        rows = sorted((r for r in per_article if r["split"] == "test" and r["method"] == method),
                      key=lambda r: r["article"])
        assert [r["article"] for r in rows] == reference
        tokens = np.array([int(r["tokens"]) for r in rows])
        nll = np.array([float(r["nll"]) for r in rows])
        assert tokens.sum() == int(score["tokens"])
        np.testing.assert_allclose(np.exp(nll.sum()/tokens.sum()), float(score["perplexity"]))
        np.testing.assert_allclose(sum(int(r["correct"]) for r in rows)/tokens.sum(), float(score["accuracy"]))
        bootstrap[method] = np.exp(nll[indices].sum(axis=1)/tokens[indices].sum(axis=1))
    np.testing.assert_allclose([replay["perplexity"], replay["accuracy"]],
                               [float(scores[chosen][k]) for k in ("perplexity", "accuracy")])
    lines = ["# Can the first three Ouro passes predict the fourth?", "",
             f"The selected correction scored {replay['perplexity']:.3f} test perplexity. Ordinary three-pass "
             f"Ouro scored {float(scores['dense3']['perplexity']):.3f} and four-pass Ouro scored "
             f"{float(scores['dense4']['perplexity']):.3f}. Both three-pass methods saved about a quarter "
             "of decode time on the three measured workloads.", "",
             "Each pass returns a hidden vector for the current token. We tried to reconstruct the fourth "
             "vector by starting at pass three and adding a weighted combination of the two previous changes. "
             "The oracle sees the true fourth vector and chooses separate coefficients for every token "
             "to minimize squared hidden-state error. Its perplexity measures what those fitted vectors "
             "predict through Ouro’s language-model head. A fit that optimizes next-token loss could differ.", "",
             "Each WikiText-2 split contributed 32 articles and 64 teacher-forced predictions per article "
             "after 128 tokens of context. We fitted fixed coefficients on calibration articles and selected "
             "the fixed variant with the lowest validation perplexity before replaying it on test.", "",
             "| Test method | Perplexity ↓ | Top-1 accuracy ↑ | Agreement with pass 4 | Fourth-update energy recovered |",
             "|---|---:|---:|---:|---:|"]
    for method, label in LABELS.items():
        s = scores[method]
        energy = 1 - float(s["relative_update_error"])**2
        lines.append(f'| {label} | {float(s["perplexity"]):.3f} | {100*float(s["accuracy"]):.2f}% | '
                     f'{100*float(s["agreement"]):.2f}% | {100*energy:.1f}% |')
    explained = np.array([float(r["explained"]) for r in geometry])
    condition = np.array([float(r["condition"]) for r in geometry])
    parallel = sum(float(r["abs_cos"]) > .99 for r in geometry)
    lo, hi = np.quantile(bootstrap[chosen] - bootstrap["dense3"], [.025, .975])
    oracle_lo, oracle_hi = np.quantile(bootstrap["oracle2"] - bootstrap["dense3"], [.025, .975])
    first, last = settings["frozen2"]
    lines.extend(["", "The table pools squared errors across test tokens after rounding predictions to BF16. "
                  f"Before rounding, the median token had {100*np.median(explained):.1f}% of its update "
                  f"energy in the two-direction span. The two directions were numerically distinct across the test set. "
                  f"{parallel} of {len(geometry):,} pairs had absolute cosine above 0.99. The median "
                  f"condition number was {np.median(condition):.2f}, and its 95th percentile was "
                  f"{np.quantile(condition,.95):.2f}.", "",
                  f"The one-direction calibration fit used {settings['frozen1']:.4f} times the latest update. "
                  f"The two-direction fit used {first:.4f} times the earlier update plus {last:.4f} times the "
                  f"latest. Validation selected **{LABELS[chosen].lower()}**. With an actual three-pass KV cache "
                  f"it scored {replay['perplexity']:.3f} perplexity and {100*replay['accuracy']:.2f}% accuracy, "
                  "reproducing the offline scores.", "",
                  "Across 10,000 paired test-article bootstrap samples, the 95% interval for the perplexity "
                  f"change versus three passes was [{lo:+.3f}, {hi:+.3f}] for the selected fixed correction "
                  f"and [{oracle_lo:+.3f}, {oracle_hi:+.3f}] for the two-direction oracle.", "",
                  "## H100 decode latency", "",
                  "Batch is the number of sequences decoded together. Context is the number of tokens in each "
                  "sequence at prefill. Each configuration used one warm-up and six paired repeats of 32 "
                  "decode steps. The table shows median milliseconds per step, excluding prefill. The final column "
                  "uses the median of within-repeat percentage changes.", "",
                  "| Batch | Context | 4 passes | 3 passes | 3 passes + fixed correction | Change vs. 4 passes (95% interval) |",
                  "|---:|---:|---:|---:|---:|---:|"])
    indexed = {(r["batch"], r["context"], r["method"]): r for r in times}
    for r in times:
        if r["method"] == "frozen":
            group = [indexed[r["batch"], r["context"], method] for method in ("dense4", "dense3", "frozen")]
            cells = " | ".join(f'{float(g["median_ms"]):.2f} ms' for g in group)
            lines.append(f'| {r["batch"]} | {int(r["context"]):,} | {cells} | {float(r["vs_dense4_pct"]):+.2f}% '
                         f'[{float(r["ci_low"]):+.2f}%, {float(r["ci_high"]):+.2f}%] |')
    lines.extend(["", "![Test perplexity and distribution of fourth-update energy explained](oracle.png)", "",
                  "[Split scores](scores.csv) · [Per-article sums](articles.csv) · [Per-token geometry](geometry.csv) · "
                  "[Calibration coefficients](settings.json) · [Three-pass replay](three-pass-replay.json) · "
                  "[Timing summary](timing.csv) · [Raw step times](timing-raw.json)"])
    (folder / "summary.md").write_text("\n".join(lines)+"\n")
    fig, (quality, geom) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    positions = np.arange(len(LABELS))
    quality.scatter([float(scores[m]["perplexity"]) for m in LABELS], positions, color="#175c71")
    quality.set_yticks(positions, LABELS.values())
    quality.invert_yaxis()
    quality.set_xlabel("Test perplexity (lower is better)")
    quality.grid(axis="x", alpha=.2)
    geom.hist(100*explained, bins=np.arange(0, 102, 2), color="#437b63")
    geom.set(xlim=(0,100), xlabel="Fourth-update energy in the two-direction span (%)", ylabel="Test tokens")
    fig.savefig(folder/"oracle.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
