"""Generate the dense vs. anchored decode report from the saved measurements."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    with (folder / "timing.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    scores = json.loads((folder / "parity.json").read_text())
    dense = {(row["batch"], row["context"]): row for row in rows if row["mode"] == "dense"}
    anchored = [row for row in rows if row["mode"] == "anchored"]

    md = ["# Ouro pass-four decoding results"]
    pilot = folder / "pilot-test-pass4.csv"
    if pilot.exists():
        with pilot.open() as handle:
            quality = {(r["arm"], int(r["rank"])): float(r["perplexity"]) for r in csv.DictReader(handle)}
        md.extend([
            "",
            "## Prediction quality of all three methods",
            "",
            "The original pilot scored 2,048 held-out WikiText-2 predictions. Each method changed the gate "
            "and up projections on pass four. Lower perplexity means better predictions.",
            "",
            "| Method | Pass-four computation | Rank | Perplexity |",
            "|---|---|---:|---:|",
        ])
        for name, description, arm, rank in [
            ("Dense Ouro (baseline)", "Compute both projections in full", "dense", 0),
            ("Anchor-only reuse", "Reuse both first-pass projections", "anchor", 0),
            ("Direct low rank", "Approximate both projections from the current input", "direct", 32),
            ("Anchored low-rank correction", "Add a low-rank update to both first-pass projections", "anchored", 32),
        ]:
            md.append(f"| {name} | {description} | {rank or '—'} | {quality[arm, rank]:.2f} |")
        md.extend([
            "",
            "Anchor-only reuse had the lowest perplexity among the shortcuts across all tested ranks "
            "(32, 64, 128 and 256). Dense Ouro had the lowest perplexity overall. "
            "[Pilot scores at every rank](pilot-test-pass4.csv)",
        ])
    md.extend([
        "",
        "## Follow-up benchmark of the rank-32 anchored correction",
        "",
        "Both versions of Ouro-1.4B ran all four passes in eager PyTorch BF16 with SDPA on one H100. "
        "They used the same checkpoint, tokens and cache settings. The correction replaced the gate and up "
        "projections in all 24 layers on pass four. Each layer reused its first-pass projections and "
        "applied a rank-32 update for the current token.",
        "",
        f"On {scores['dense']['tokens']:,} held-out WikiText-2 positions, dense logits matched the original "
        f"checkpoint exactly. Perplexity was **{scores['dense']['perplexity']:.3f}** for dense Ouro and "
        f"**{scores['anchored']['perplexity']:.3f}** with the correction. Lower perplexity is better.",
        "",
        "![Change in decode latency compared with dense Ouro](paired-latency.png)",
        "",
        "| Batch | Context tokens | Dense (ms/step) | Anchored (ms/step) | Paired latency change (95% interval) |",
        "|---:|---:|---:|---:|---:|",
    ])
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    labels = []
    for i, row in enumerate(anchored):
        batch, context = row["batch"], row["context"]
        base_ms = float(dense[batch, context]["median_ms"])
        corrected_ms = float(row["median_ms"])
        change, low, high = (float(row[f"vs_dense_{key}"]) for key in ("pct", "ci_low", "ci_high"))
        labels.append(f"Batch {batch}, {int(context):,} tokens")
        ax.errorbar(change, i, xerr=[[change - low], [high - change]], fmt="o", capsize=4, color="#1e596d")
        md.append(f"| {batch} | {int(context):,} | {base_ms:.2f} | {corrected_ms:.2f} | "
                  f"{change:+.2f}% [{low:+.2f}, {high:+.2f}] |")
    ax.axvline(0, color="0.45", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel("Change in latency vs. dense Ouro (%)")
    ax.set_title("Rank-32 correction on pass four")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(folder / "paired-latency.png", dpi=180)
    plt.close(fig)
    md.extend([
        "",
        "Times are median milliseconds per decode step. Each workload used ten paired repeats of 32 steps "
        "after warm-up. Each version ran first five times. The percentage is the median change within pairs. "
        "Positive values mean the correction took longer. Intervals bootstrap the ten pairs from this session.",
        "",
        "[Aggregated timings](timing.csv) · [Raw step times and order](timing-raw.json) · [Quality metrics](parity.json)",
    ])
    (folder / "summary.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
