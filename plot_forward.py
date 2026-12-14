"""Generate the dense vs. anchored decode report from the saved measurements."""
import argparse
import csv
import json
import os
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
    benchmark_rank = json.loads((folder / "timing-raw.json").read_text())["rank"]
    dense = {(row["batch"], row["context"]): row for row in rows if row["mode"] == "dense"}
    anchored = [row for row in rows if row["mode"] == "anchored"]

    md = ["# Ouro pass-four decoding results"]
    if folder.name == "forward" and (folder.parent / "loop-oracle" / "summary.md").exists():
        md.extend(["", "See the [fourth-pass extrapolation experiment](../loop-oracle/summary.md) for hidden-state recovery, next-token scores and latency with a three-pass cache."])
    pilot = folder / "pilot-test-pass4.csv"
    sweep = folder.parent / "speed-quality"
    note = folder.parent / "nla-dec13"
    if pilot.exists() and (sweep / "timing.csv").exists():
        from report_experiments import speed_section
        if (note / "summary.md").exists():
            with (note / "bf16-quality.csv").open() as handle:
                scores_by_name = {r["name"]: float(r["perplexity"]) for r in csv.DictReader(handle)}
            with (note / "bf16-timing.csv").open() as handle:
                cached_changes = [float(r["vs_dense_pct"]) for r in csv.DictReader(handle)
                                  if r["name"] == "cached_r1024"]
            md.extend(["", "## December 13 cached-offset run", "",
                       f"The new output-aware cached method scored **{scores_by_name['cached_r1024']:.2f}** "
                       f"perplexity at rank 1024 against **{scores_by_name['native']:.2f}** for dense Ouro. "
                       f"Its paired BF16 latency changes ranged from **{min(cached_changes):+.2f}%** to "
                       f"**{max(cached_changes):+.2f}%** across the three workloads. "
                       "[Fitting comparisons, task accuracy, INT4, fewer-pass controls and profiler results]"
                       "(../nla-dec13/summary.md)"])
        md.extend(["", *speed_section(sweep, "../speed-quality/"), "",
                   "![Decode latency for every method and rank](../speed-quality/latency.png)"])
    if pilot.exists():
        followups = sorted(folder.parent.glob("forward-r*/rollout.csv"),
                           key=lambda path: int(path.parent.name.removeprefix("forward-r")))
        quality_files = [pilot, *followups]
        quality = {}
        for path in quality_files:
            with path.open() as handle:
                for row in csv.DictReader(handle):
                    key = (row["arm"], int(row["rank"]))
                    observation = (float(row["perplexity"]), int(row["tokens"]))
                    if key in quality and quality[key] != observation:
                        raise ValueError(f"Conflicting quality scores for {key} in {path}")
                    quality[key] = observation
        tokens = quality["dense", 0][1]
        if any(count != tokens for _, count in quality.values()):
            raise ValueError("The rank sweep must score the same number of tokens")
        md.extend([
            "",
            "## Earlier prediction-quality runs",
            "",
            f"All methods scored the same {tokens:,} held-out WikiText-2 predictions. "
            f"Dense Ouro scored **{quality['dense', 0][0]:.2f}** perplexity. Reusing the first-pass "
            f"projections without updating them scored **{quality['anchor', 0][0]:.2f}**. Lower is better.",
            "",
            "Direct low rank approximates the gate and up projections from the current input. "
            "Anchored correction adds a low-rank update to the exact first-pass projections. "
            "Both methods change only pass four in all 24 layers.",
            "",
            "| Rank | Direct low rank | Anchored correction |",
            "|---:|---:|---:|",
        ])
        ranks = sorted({rank for _, rank in quality if rank > 0})
        for rank in ranks:
            md.append(f"| {rank} | {quality['direct', rank][0]:.2f} | {quality['anchored', rank][0]:.2f} |")
        better = [rank for rank in ranks if max(quality[arm, rank][0] for arm in ("direct", "anchored"))
                  < quality["anchor", 0][0]]
        if better:
            md.extend(["", f"Rank {better[0]} was the first tested rank where both low-rank methods "
                       "achieved lower perplexity than anchor-only reuse."])
        links = ["[Original pilot scores](pilot-test-pass4.csv)"]
        for path in quality_files[1:]:
            label = path.parent.name.removeprefix("forward-r")
            links.append(f"[Rank {label} scores]({os.path.relpath(path, folder)})")
        md.extend(["", " · ".join(links)])
        if len(quality_files) > 1:
            md.extend([
                "", "## Earlier anchored decode latency", "",
                "Each value is the median paired change against dense Ouro in the same H100 session. "
                "Positive values mean slower decoding. The linked reports contain the intervals and raw timings.",
                "",
                "| Rank | Batch 1, 512 tokens | Batch 1, 8,192 tokens | Batch 4, 512 tokens |",
                "|---:|---:|---:|---:|",
            ])
            for path in quality_files:
                with (path.parent / "timing.csv").open() as handle:
                    changes = {(int(r["batch"]), int(r["context"])): float(r["vs_dense_pct"])
                               for r in csv.DictReader(handle) if r["mode"] == "anchored"}
                rank = json.loads((path.parent / "timing-raw.json").read_text())["rank"]
                report = os.path.relpath(path.parent / "summary.md", folder)
                label = str(rank) if path == pilot else f"[{rank}]({report})"
                cells = [f"{changes[case]:+.2f}%" for case in [(1, 512), (1, 8192), (4, 512)]]
                md.append("| " + " | ".join([label, *cells]) + " |")
    elif (folder / "rollout.csv").exists():
        md.extend(["", "[Scores for all three methods](rollout.csv) · [Rollout settings](rollout.json) · [Fit settings](fit.json)"])
    md.extend([
        "",
        f"## Follow-up benchmark of the rank-{benchmark_rank} anchored correction",
        "",
        "Both versions of Ouro-1.4B ran all four passes in eager PyTorch BF16 with SDPA on one H100. "
        "They used the same checkpoint, tokens and cache settings. The correction replaced the gate and up "
        "projections in all 24 layers on pass four. Each layer reused its first-pass projections and "
        f"applied a rank-{benchmark_rank} update for the current token.",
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
    ax.set_title(f"Rank-{benchmark_rank} correction on pass four")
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
