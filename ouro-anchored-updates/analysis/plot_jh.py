from pathlib import Path
import csv
from orx_figstyle import WIDE, PALETTE, figure_grid, panel_labels, save, use_style

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "e05-e10-d60g2mcf"
LABELS = {
    "depth3": "Three dense passes",
    "anchor-control": "Reuse only",
    "direct-control": "Direct rank 256",
    "passes-2": "Anchored rank 256",
}


def main():
    use_style()
    with (RUN / "test-timing.csv").open() as f:
        timing = {row["variant"]: row for row in csv.DictReader(f)
                  if row["batch"] == "1" and row["context"] == "512"}
    with (RUN / "test-quality.csv").open() as f:
        quality = {row["variant"]: row for row in csv.DictReader(f)}
    fig, axes = figure_grid(1, 2, width=WIDE, ratio=.32, sharey=True)
    for ax in axes:
        ax.axvline(0, color="#475569", lw=.9)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.35)
        ax.grid(axis="y", visible=False)
    for y, name in enumerate(LABELS):
        t, q = timing[name], quality[name]
        estimates = [
            [-float(t[k]) for k in ("saving_pct", "saving_high", "saving_low")],
            [float(q[k]) for k in ("ppl_pct", "ppl_low", "ppl_high")],
        ]
        for ax, (value, left, right) in zip(axes, estimates):
            highlight = name == "passes-2"
            color = PALETTE["red"] if highlight else "#254A63"
            ax.plot([left, right], [y, y], color=color, lw=1.5)
            ax.plot(value, y, marker="D" if highlight else "o", ms=4, color=color)
            ax.annotate(f"{value:+.2f}", (right, y), xytext=(5, 0), textcoords="offset points",
                        color=color, va="center", fontsize=7)
    axes[0].set(ylabel="Inference method", yticks=range(4), yticklabels=list(LABELS.values()), ylim=(3.5, -.5),
                xlim=(-29, 21), xticks=[-20, -10, 0, 10, 20], xlabel="Median decode time vs. dense (%)")
    axes[1].set(xlim=(-4, 87), xticks=[0, 20, 40, 60, 80], xlabel="Test perplexity vs. dense (%)")
    panel_labels(axes)
    save(fig, str(ROOT / "jh-comparison"))


if __name__ == "__main__":
    main()
