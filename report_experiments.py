"""Generate paired speed/quality reports for the Ouro sweeps."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CASES = ((1,512),(1,8192),(4,512))
NAMES = {"native":"Original Ouro", "dense":"Matched dense", "anchor":"Anchor-only",
         "direct":"Direct", "anchored":"Anchored"}


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write_md(path, lines):
    path.write_text("\n".join(lines) + "\n")


def speed_section(folder, prefix=""):
    scores = read_csv(folder / "quality.csv")
    timings = read_csv(folder / "timing.csv")
    native = next(r for r in scores if r["method"] == "native")
    index = {(r["method"],r["rank"], int(r["batch"]),int(r["context"])):r for r in timings}
    lines = ["## Decode speed and quality at every rank", "",
             "All variants use the same checkpoint, four passes and BF16 SDPA on one H100. Each low-rank "
             "variant uses contiguous factors from the same rank-1024 fit. Quality and latency were remeasured "
             "with those exact factors. Perplexity and next-token accuracy use 2,048 held-out WikiText-2 "
             "predictions. Lower perplexity and higher accuracy are better.", "",
             "Original Ouro uses the checkpoint’s native decoder and is the timing baseline. Matched dense uses "
             "the experiment’s layer forward with full projections. Its logits matched native Ouro exactly.", "",
             "The last three columns give paired changes in milliseconds per decode step relative to "
             "original Ouro, expressed as percentages. Negative means faster. Each workload used ten "
             "repeats of 32 steps after warm-up, with identical teacher-forced tokens in every variant.", "",
             "| Method | Rank | Perplexity | Accuracy | B1 / 512 | B1 / 8,192 | B4 / 512 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for s in scores:
        key = s["method"], s["rank"]
        deltas = [float(index[key[0], key[1], b, c]["vs_native_pct"]) for b,c in CASES]
        cells = [f"{d:+.2f}%" for d in deltas]
        lines.append(f"| {NAMES[key[0]]} | {key[1] if key[1]!='0' else '—'} | "
                     f"{float(s['perplexity']):.2f} | {100*float(s['accuracy']):.2f}% | " +
                     " | ".join(cells) + " |")
    shortcuts = [s for s in scores if s["method"] not in ("native","dense")]
    best = min(shortcuts,key=lambda s:float(s["perplexity"]))
    per_article = read_csv(folder / "quality-per-article.csv")
    base_losses = {r["article"]:float(r["nll_sum"])/int(r["tokens"])
                   for r in per_article if r["method"] == "native"}
    diffs = [float(r["nll_sum"])/int(r["tokens"])-base_losses[r["article"]] for r in per_article
             if (r["method"],r["rank"]) == (best["method"],best["rank"])]
    draws = np.random.default_rng(42).choice(diffs,(10000,len(diffs))).mean(axis=1)
    lo, hi = np.exp(np.quantile(draws,[.025,.975]))
    lines.extend(["", f"The best shortcut by perplexity was {NAMES[best['method']].lower()} "
                  f"at rank {best['rank']} ({float(best['perplexity']):.2f}). Original Ouro scored "
                  f"{float(native['perplexity']):.2f}. For that shortcut, the 95% paired article-bootstrap "
                  f"interval for perplexity divided by original Ouro perplexity was {lo:.2f}–{hi:.2f}.", "",
                  f"[Absolute latency, tokens/s and 95% bootstrap intervals]({prefix}timing.csv) · "
                  f"[Quality scores]({prefix}quality.csv) · [Raw step times]({prefix}timing-raw.jsonl)"])
    return lines


def speed_report(folder):
    lines = speed_section(folder)
    timing = read_csv(folder/"timing.csv")
    fig, axes = plt.subplots(1,3,figsize=(10,5.6),sharey=True,layout="constrained")
    for ax,(batch,ctx) in zip(axes,CASES):
        rows = [r for r in timing if r["method"] != "native" and
                (int(r["batch"]),int(r["context"]))==(batch,ctx)]
        labels = []
        for i,r in enumerate(rows):
            val,lo,hi = (float(r[k]) for k in ("vs_native_pct","ci_low","ci_high"))
            labels.append(NAMES[r["method"]] + (f' {r["rank"]}' if r["rank"]!="0" else ""))
            color = {"direct":"#167a69","anchored":"#aa592b"}.get(r["method"],"#45566b")
            ax.errorbar(val,-i,xerr=[[val-lo],[hi-val]],fmt="o",color=color,capsize=2,ms=4)
        ax.axvline(0,color="0.5",ls="--",lw=1)
        ax.grid(axis="x",alpha=.2)
        ax.set_title(f"Batch {batch}, {ctx:,} context")
        ax.set_xlabel("Latency change (%)")
        ax.set_yticks([-i for i in range(len(rows))],labels)
    fig.suptitle("Cached decode latency relative to original Ouro")
    fig.savefig(folder/"latency.png",dpi=160)
    plt.close(fig)
    write_md(folder/"summary.md",["# Ouro speed and quality", "",*lines,"",
                                "![Paired latency changes and 95% intervals](latency.png)"])


def plot_note_engine(folder, engine, scores, timing, names):
    fig, (quality_ax, speed_ax) = plt.subplots(1, 2, sharey=True,
                                               figsize=(10, max(3.3, .36*len(scores)+1.4)),
                                               layout="constrained")
    labels = [names[s["name"]] for s in scores]
    values = [float(s["perplexity"]) for s in scores]
    positions = -np.arange(len(scores))
    quality_ax.scatter(values, positions, color="#1e596d", s=23)
    quality_ax.axvline(values[0], ls="--", lw=1, color="0.5")
    quality_ax.set_xlabel("WikiText-2 perplexity")
    quality_ax.set_yticks(positions, labels)
    if max(values) / min(values) > 5:
        quality_ax.set_xscale("log")
    for i, (case, color) in enumerate(zip(CASES, ("#147461", "#b36923", "#695393"))):
        batch, context = case
        vals = [timing[s["name"], batch, context] for s in scores]
        delta = np.array([float(r["vs_dense_pct"]) for r in vals])
        lo = np.array([float(r["ci_low"]) for r in vals])
        hi = np.array([float(r["ci_high"]) for r in vals])
        speed_ax.errorbar(delta, positions + (i-1)*.19, xerr=[delta-lo, hi-delta],
                          fmt="o", ms=3, capsize=2, color=color, label=f"B{batch}, {context:,}")
    speed_ax.axvline(0, color="0.5", ls="--", lw=1)
    speed_ax.set_xlabel("Paired latency change vs. engine baseline (%)")
    speed_ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.13), ncol=3, frameon=False)
    for ax in (quality_ax, speed_ax):
        ax.grid(axis="x", alpha=.2)
    fig.savefig(folder/f"{engine}-speed-quality.png", dpi=160)
    plt.close(fig)


def note_report(folder):
    rows = [r for path in sorted(folder.glob("sites-*.csv")) for r in read_csv(path)]
    if not rows:
        raise ValueError("No site measurements")
    lines = ["# December 13 method results", "",
             "This experiment fits a separate orthogonal input basis for every physical layer and later "
             "pass. The cached variant computes the full first-pass gate/up result and subtracts "
             "its low-rank approximation on that pass. Later it adds that cached offset to the "
             "approximation of the current input. Timing includes building, reading and adding the offset. "
             "The earlier sweep used an unrestricted two-factor fit pooled across passes. This run uses "
             "per-pass orthogonal input projectors and a smaller calibration sample. The explicit-delta "
             "control in this run isolates the effect of caching with identical fitted factors.",
             "", "## Decode speed and quality", "",
             "The fixed-rank rows use pass four unless the table specifies a pass schedule. The output-aware basis uses four power iterations.", "",
             "WikiText-2 uses 2,048 next-token targets. LAMBADA uses exact last-word prediction on a "
             "fixed random sample of 64 English test examples. Each latency change compares the variant "
             "with its own engine’s four-pass dense baseline, using six paired repeats of 16 decode steps "
             "per workload. Negative means faster. Peak is the largest allocated CUDA memory among the "
             "three workloads, including the model, active factors, prefill and cache.", ""]
    names = {"native":"Original (4 passes)", "dense_depth2":"Dense, 2 passes", "dense_depth3":"Dense, 3 passes",
             "anchor_only":"Anchor-only, pass 4","cached_p234_r32":"Cached, passes 2–4, rank 32",
             "cached_p234_adaptive":"Cached, passes 2–4, validation-selected ranks"}
    for rank in (32,64,128,256,512,1024):
        names.update({f"{k}_r{rank}":f"{title}, rank {rank}" for k,title in
                      (("direct","Direct"),("delta","Explicit delta"),("cached","Cached offset"),
                       ("input_cached","Input-only fit, cached offset"))})
    for engine,title in (("bf16","BF16"),("int4","Packed INT4 weights, BF16 activations")):
        scores = read_csv(folder/f"{engine}-quality.csv")
        timing = read_csv(folder/f"{engine}-timing.csv")
        if engine == "bf16" and (folder/"bf16-extra-timing.csv").exists():
            scores += [r for r in read_csv(folder/"bf16-extra-quality.csv") if r["name"]!="native"]
            timing += [r for r in read_csv(folder/"bf16-extra-timing.csv") if r["name"]!="native"]
            def sort_key(r):
                name = r["name"]
                for i, method in enumerate(("direct", "cached")):
                    if name.startswith(method+"_r"):
                        return (1, int(name.split("_r")[1]), i)
                return (0 if name in ("native","dense_depth2","dense_depth3","anchor_only") else 2, 0, 0)
            scores.sort(key=sort_key)
        ix = {(r["name"],int(r["batch"]),int(r["context"])):r for r in timing}
        lines.extend([f"### {title}","",
            "| Method | Perplexity | Next-token accuracy | LAMBADA correct / 64 | B1 / 512 | B1 / 8,192 | B4 / 512 | Peak GiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for r in scores:
            ms = [ix[r["name"],b,c] for b,c in CASES]
            deltas = [f"{float(i['vs_dense_pct']):+.2f}%" for i in ms]
            lines.append(f"| {names[r['name']]} | {float(r['perplexity']):.2f} | "
                         f"{100*float(r['accuracy']):.2f}% | {round(64*float(r['lambada_exact']))} | " +
                         " | ".join(deltas) + f" | {max(float(i['peak_allocated_mib']) for i in ms)/1024:.2f} |")
        plot_note_engine(folder, engine, scores, ix, names)
        lines.extend(["", f"![{title} speed and quality]({engine}-speed-quality.png)"])
        base_ms = [f"{float(ix['native',b,c]['median_ms']):.2f}" for b,c in CASES]
        lines.extend(["","Dense baseline latency in the three workloads was " + ", ".join(base_ms) + " ms/step, respectively.",
                      "", f"[Quality and logit divergence]({engine}-quality.csv) · "
                      f"[Timings, 95% intervals and peak memory]({engine}-timing.csv) · "
                      f"[Individual task outcomes]({engine}-lambada.csv)", ""])
    bfq = {r["name"]:r for r in read_csv(folder/"bf16-quality.csv")}
    bft = read_csv(folder/"bf16-timing.csv")
    if (folder/"bf16-extra-timing.csv").exists():
        extra = read_csv(folder/"bf16-extra-timing.csv")
        bfq.update({r["name"]:r for r in read_csv(folder/"bf16-extra-quality.csv") if r["name"]!="native"})
        bft.extend(r for r in extra if r["name"]!="native")
        lines.extend(["Intermediate BF16 ranks (64, 128, 256, 512) were interleaved with their own "
                      "original-Ouro baseline in a second session. "
                      "[Intermediate-rank confidence intervals and baseline times](bf16-extra-timing.csv) · "
                      "[Intermediate-rank scores](bf16-extra-quality.csv)", ""])
    base = float(bfq["native"]["perplexity"])
    eligible = [r for r in bft if r["name"]!="native" and float(r["vs_dense_pct"]) < 0
                and float(bfq[r["name"]]["perplexity"]) <= base
                and float(bfq[r["name"]]["accuracy"]) >= float(bfq["native"]["accuracy"])]
    if not eligible:
        lines.extend(["**Speed and quality together.** No BF16 variant had lower median latency in "
                      "any measured workload while meeting both original Ouro’s WikiText-2 perplexity "
                      "and its next-token accuracy.", ""])
    depth3 = bfq["dense_depth3"]
    depth3_pct = [float(r["vs_dense_pct"]) for r in bft if r["name"]=="dense_depth3"]
    lines.extend([f"Executing three full BF16 passes changed latency by {min(depth3_pct):+.2f}% to "
                  f"{max(depth3_pct):+.2f}%, with perplexity {float(depth3['perplexity']):.2f} and "
                  f"{round(64*float(depth3['lambada_exact']))}/64 LAMBADA completions. The four-pass "
                  f"baseline scored {base:.2f} and {round(64*float(bfq['native']['lambada_exact']))}/64.", ""])
    lowq = {r["name"]:r for r in read_csv(folder/"int4-quality.csv")}
    lowt = read_csv(folder/"int4-timing.csv")
    name = "cached_r1024"
    ratios = [float(r["vs_dense_pct"]) for r in lowt if r["name"]==name]
    lines.extend([f"With packed INT4 projections, the rank-1024 cached method scored "
                  f"{float(lowq[name]['perplexity']):.2f} perplexity versus "
                  f"{float(lowq['native']['perplexity']):.2f} for the INT4 baseline. "
                  f"Paired latency changed by {min(ratios):+.2f}% to {max(ratios):+.2f}% "
                  "relative to that baseline.", ""])
    for rank in (32,1024):
        cached, delta = bfq[f"cached_r{rank}"], bfq[f"delta_r{rank}"]
        lines.extend([f"With the same output-aware basis at rank {rank}, the BF16 cached offset "
                      f"scored {float(cached['perplexity']):.2f} perplexity and the explicit delta "
                      f"scored {float(delta['perplexity']):.2f}.", ""])
    parity = json.loads((folder/"bf16-parity.json").read_text())
    lines.extend([f"The two algebraic forms agreed to a maximum relative difference of "
                  f"{parity['max_fp32_relative_error']:.2e} on FP32 probes. BF16 rounds intermediates "
                  "at different points in the two decode paths. The per-article files retain the paired "
                  "quality scores.", ""])
    lines.extend(["INT4 uses PyTorch’s packed CUDA weight-only kernel with groups of "
                  "128 and affine scales/offsets. All 168 attention and MLP projections are packed. "
                  "The embedding and language-model head retain their original precision. The cached "
                  "method reuses the fitted input bases and precomputes the left factors from reconstructed "
                  "INT4 weights. [Kernel verification](int4-backend.json)", "",
                  "## Fitting and local projection error", "",
                  "Per site, 2,048 training rows and 512 rows from each held-out split were sampled across "
                  "articles. The output-aware solver runs randomized block power with QR on the gate/up "
                  "outputs in isometric QR coordinates, then pulls back the output basis and refines the "
                  "orthogonal input projector against the measured training output loss. The input-only "
                  "ablation iterates directly on input changes. The rank-r output SVD gives the unrestricted "
                  "training optimum; the input projector and held-out predictions have a different constraint. "
                  "CUR samples physical channels and calibration rows by SVD leverage. Its timing includes "
                  "the SVD it uses. Fit times exclude shared weight QR, data transfers and output transformation.",
                  "", "Median pass-four anchored test error across 24 layers, normalized by the full dense "
                  "gate/up output RMS. Fit times are per-site medians.", "",
                  "| Solver | Rank | Relative RMS | Median site p95 | Worst token across sites | RMS bound | Fit ms | Fit peak MiB |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    labels = {"output_power2":"Output power, 2 iterations","output_power4":"Output power, 4 iterations",
              "input_power4":"Input power, 4 iterations","output_svd_oracle":"Full output SVD",
              "output_svd_projector":"SVD-initialized input projector","output_cur":"CUR"}
    for rank in (32,1024):
        for solver,label in labels.items():
            group = [r for r in rows if (r["split"],r["method"],r["pass_no"],r["rank"],r["solver"])
                     ==("test","anchored","4",str(rank),solver)]
            value = lambda key: median(float(r[key]) for r in group)
            bound = f"{value('bound_relative_rms'):.3f}" if group[0]["bound_relative_rms"] else "—"
            lines.append(f"| {label} | {rank} | {value('relative_rms'):.4f} | {value('p95'):.4f} | "
                         f"{max(float(r['worst']) for r in group):.3f} | {bound} | {value('fit_ms'):.1f} | {value('fit_peak_mib'):.1f} |")
    energy = {32:[],1024:[]}
    for path in sorted(folder.glob("spectra-*.npz")):
        with np.load(path) as singular:
            spectrum = singular["anchored_pass4"].astype(float)
        for rank in energy:
            energy[rank].append(np.sum(spectrum[:rank]**2)/np.sum(spectrum**2))
    lines.extend(["", f"For the pass-four output deltas, the median fraction of calibration squared "
                  f"singular-value energy in the leading 32 directions was {100*median(energy[32]):.1f}%. "
                  f"At rank 1024 it was {100*median(energy[1024]):.1f}%."])
    fig, axes = plt.subplots(1,3,figsize=(10,3.8),sharey=True,layout="constrained")
    ranks = (32,64,128,256,512,1024)
    for p, ax in enumerate(axes,2):
        for solver,label,color in (("output_power4","Output power","#167461"),
                                   ("input_power4","Input power","#b36923"),
                                   ("output_svd_oracle","Output SVD","#536983"),
                                   ("output_cur","CUR","#8a5488")):
            values = [median(float(r["relative_rms"]) for r in rows if
                             (r["split"],r["method"],r["solver"],r["pass_no"],r["rank"])
                             ==("test","anchored",solver,str(p),str(rank))) for rank in ranks]
            ax.plot(ranks,values,marker="o",ms=3,color=color,label=label)
        ax.set_xscale("log",base=2)
        ax.set_xticks(ranks,[str(r) for r in ranks],rotation=35)
        ax.set_title(f"Pass {p}")
        ax.set_xlabel("Rank")
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Median layer relative RMS error")
    axes[-1].legend(fontsize=8,frameon=False)
    fig.savefig(folder/"projection-error.png",dpi=160)
    plt.close(fig)
    lines.extend(["","![Held-out anchored projection error across six ranks](projection-error.png)"])
    useful = read_csv(folder/"useful-rank.csv")
    lines.extend(["", "## Useful rank and timing ceiling", "",
                  "A site qualifies at the smallest tested rank reaching a common projection error tolerance. "
                  "The adaptive rollout uses validation at 25% relative RMS at each layer/pass. A site "
                  "that misses the threshold at every tested rank runs dense. The following counts are "
                  "for validation and the four-iteration output-aware solver.", "",
                  "| Pass | Both qualify | Only anchored | Only direct | Neither | Anchored lower rank among both |",
                  "|---:|---:|---:|---:|---:|---:|"])
    for p in (2,3,4):
        ranks = {(r["method"],int(r["layer"])):int(r["rank"]) if r["rank"] else None for r in useful
                 if r["solver"]=="output_power4" and r["split"]=="validation" and float(r["tolerance"])==.25
                 and int(r["pass_no"])==p}
        counts = [0]*5
        for layer in range(24):
            a,d = ranks["anchored",layer],ranks["direct",layer]
            counts[0 if a and d else 1 if a else 2 if d else 3] += 1
            counts[4] += int(bool(a and d and a<d))
        lines.append(f"| {p} | " + " | ".join(map(str,counts)) + " |")
    chosen = [r for r in useful if r["solver"]=="output_power4" and r["method"]=="anchored"
              and r["split"]=="validation" and float(r["tolerance"])==.25]
    used = sum(bool(r["rank"]) for r in chosen)
    lines.extend(["", f"The validation-selected rollout approximated {used} of the {len(chosen)} "
                  f"layer/pass sites and used the full projections at the other {len(chosen)-used}."])
    ratios = [float(r["max_error_to_bound"]) for r in rows if r["max_error_to_bound"]]
    lines.extend(["", f"Across the measured orthogonal-projector sites and splits, the largest per-token "
                  f"ratio of actual output error to the operator-norm bound was {max(ratios):.3f}. "
                  "The bound uses the dense weight spectral norm times the omitted input norm. The next "
                  "singular value describes optimal training spectral error for an unrestricted approximation. "
                  "[Ranks at 10%, 25% and 50% RMS tolerance](useful-rank.csv)", "",
                  "CUDA events bracket the 48 eligible gate/up projections on pass four. Their elapsed device-stream time "
                  "includes dispatch gaps between the event markers and is compared with a separate uninstrumented end-to-end decode measurement. Half of "
                  "that share is the estimated saving if those kernels run twice as fast, before caching overhead.", "",
                  "| Engine | Batch | Context | Eligible event-span share | Estimated saving at 2× |",
                  "|---|---:|---:|---:|---:|"])
    for engine in ("bf16","int4"):
        for r in read_csv(folder/f"{engine}-ceiling.csv"):
            vals = [f"{float(r[k]):.2f}%" if r[k] else "unavailable" for k in ("span_share_pct","half_span_saving_pct")]
            lines.append(f"| {engine.upper()} | {r['batch']} | {int(r['context']):,} | "+" | ".join(vals)+" |")
    ceilings = [float(r["span_share_pct"]) for r in read_csv(folder/"bf16-ceiling.csv")
                if r["span_share_pct"]]
    if ceilings:
        high = max(ceilings)
        lines.extend(["", f"The largest measured BF16 pass-four event-span share was {high:.2f}%. "
                      f"At twice the projection speed the largest estimated end-to-end saving is "
                      f"{high/2:.2f}% before offset overhead."])
        if high/2 < 10:
            lines.extend(["", "**Kernel decision.** The measured ceiling for a twofold projection "
                          "speedup falls below the proposal’s 10% end-to-end pilot target on all three "
                          "workloads. These results do not justify a custom pass-four kernel under that criterion."])
    jac = read_csv(folder/"jacobian.csv")
    lines.extend(["", "## Loop dynamics", "",
                  "With historical KV fixed, eight held-out current-token states were probed in FP32. "
                  "The power iteration measures local sensitivity. The observed update ratio measures "
                  "successive changes along the actual four-pass trajectory.", "",
                  "| Pass | Median power norm after 16 iterations | Median Ritz radius | Median observed update ratio |",
                  "|---:|---:|---:|---:|"])
    for p in (2,3,4):
        g = [r for r in jac if int(r["pass_number"])==p]
        stats = [median(float(r[k]) for r in g) for k in ("power_norm_16","ritz_radius","increment_ratio")]
        lines.append(f"| {p} | "+" | ".join(f"{v:.3f}" for v in stats)+" |")
    lines.extend(["", "[Per-token loop diagnostics](jacobian.csv) · [BF16 profile](bf16-ceiling.csv) · "
                  "[INT4 profile](int4-ceiling.csv) · [LAMBADA dataset](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4)"])
    write_md(folder/"summary.md", lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if (folder/"quality.csv").is_file():
        speed_report(folder)
    else:
        note_report(folder)
