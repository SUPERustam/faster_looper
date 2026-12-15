# Reproducing the results

The directory is self-contained for statistical verification. It excludes model weights, activations, the dataset, full prompt text, binary calibration tensors and machine identities. Repeating inference requires the original pinned inputs on JH. The runs used the original four-pass BF16 checkpoint. They performed inference and closed-form calibration only.

## Check the tables locally

Run from the root of this directory in a writable location. Use Python 3.10+ and NumPy, with assertions enabled. These commands do not launch experiments or require a GPU.

```bash
python3 -B verify.py
python3 -B verify.py --full
```

The first command verifies the exported source digests, exact configurations, stored result digests and distribution checksums when present. The full command also checks the five numerical identities, rebuilds fourteen tables in a temporary directory, and compares them with the publication copies. It then rebuilds Results.md and Costs.md from the verified tables and checks their bytes. Small numeric tolerances allow harmless floating-point differences between library builds. For an isolated environment, the full replay can also be run with `uv run --no-project --with numpy==2.5.5 python -B verify.py --full`.

[generate_tables.py](generate_tables.py) reads the raw records, verifies progress and metrics, checks order balance and matched IDs, and recomputes point estimates and intervals. [reports.py](reports.py) rebuilds the two detailed Markdown reports, including the additive warm and preparation cost check. [analyze_final.py](analyze_final.py) checks the freeze, test windows, train/validation disjointness, per-position scores, test trajectories, stress outcomes and timing labels. It independently reconstructs the full random timing order from the frozen seed. It recomputes the ranking and sensitivity analysis. The source of a quoted timing is the corresponding synchronized request or step in the matching seven-arm cohort. All pairwise requests remain available as JSON under the run ID given in [Registry.json](Registry.json).

To rebuild the export manually, use a copy of the directory. Rebuilding in place may change export hashes if a different plotting or numerical stack is installed.

```bash
python3 -B generate_tables.py
python3 -B analyze_final.py
python3 -B reports.py .
uv run --no-project --with numpy==2.5.5 --with matplotlib==3.11.2 python -B figs/request_savings.py
uv run --no-project --with reportlab==5.1.3 --with pypdf==7.4.0 python -B make_brief.py
```

### Data boundaries

* Each run has a state record and a digest-checked result. Distribution copies retain the measurement progress records in progress.txt and omit machine identifiers. The original logs, state files, tensor banks and calibration products remain on JH. Local working copies may also contain the full logs.
* Quality records include token labels, predictions, per-position losses, the original score digest, and counts of changed logit and cache words. Timings retain the actual arm order, synchronized times and the generated token IDs. Equality of the underlying tensor words is checked on the GPU. The offline replay verifies the stored counts and recomputes aggregate scores and ID agreements. The full logits and caches are not distributed, so independent regeneration of those word comparisons needs the model.
* T1 and T2 share both control implementations and prompt offsets. A workload has 35, 21 or 35 groups. Each endpoint repeats twice, giving 182 blocks per endpoint in each cohort. Multiplying 364 by seven gives 2,548 timed requests per cohort. The decoded step metric is time per sequential move of all batch rows. It is not divided by batch size.
* The 95% intervals resample complete groups 20,000 times, preserving their reversed pairs. A second 50,000-draw analysis provides two-sided percentile intervals at 1−0.05/15 for the five methods and three workloads, separately for each contrast and endpoint. Mean scores weight the three workloads equally, with independent within-workload resampling. The supplementary five-way intervals for the means use 1−0.05/5. These percentile and Bonferroni sensitivity checks are approximate. They do not address every source of model-selection bias or host variation.
* [Panel coverage](Panel-coverage.csv) reports 57 source articles. The short, long and batch panels touch 3, 35 and 21 articles respectively, with two articles crossing workload boundaries. Eighteen of the 35 short groups touch the same article. The article sensitivity drops all groups touching one article together across all three workloads, including windows crossing article boundaries. It is a stability diagnostic. It does not turn overlapping article populations into independent draws. There is one shuffle seed and one host. The public test corpus was used in older campaigns. No rank or tolerance was tuned on the current test outcomes.

### Files to read

| File | Meaning |
|---|---|
| [Ledger.csv](Ledger.csv) | Experiment IDs, closest comparisons, evidence, decisions, timing contrasts and checksums |
| [Latency.csv](Latency.csv) | Every paired contrast including reciprocal comparisons. For a fixed arm, saving is the median of 100 × (1 − arm time / reference time). Subtracting separately pooled medians generally gives a different result |
| [Five-methods.csv](Five-methods.csv) | Full and split endpoints, medians, milliseconds saved, relative saving, ratios, bootstrap intervals, arm-order and leave-one-out checks |
| [Ranking.csv](Ranking.csv) | Predeclared averages across three shapes, with stratified bootstrap and order sensitivity |
| [Implementations.csv](Implementations.csv) | Absolute latencies, empirical tails, split prefill time and work counters for every implementation, including controls |
| [Ablation-work.csv](Ablation-work.csv) | Counts of corrections and waves or restores over distinct groups, paired with the immediate control. Equal counts do not guarantee identical execution |
| [Setup.csv](Setup.csv) | Model, shared packing, private construction, graph setup, first post-setup request, and peak and resident memory fields |
| [Article-sensitivity.csv](Article-sensitivity.csv), [Panel-coverage.csv](Panel-coverage.csv) | Per-article omission results and counts of articles, prompt groups, offsets and shared sources |
| [Controls.csv](Controls.csv) | Repeated original and Fused comparison plus exploratory nearest INT8 and frequency comparisons with Fused. The two cheap choices across three workloads use a six-comparison sensitivity interval per endpoint |
| [Quality.csv](Quality.csv), [Stress.csv](Stress.csv), [Timing-audits.csv](Timing-audits.csv) | Held-out agreement on every target, separate failure injection and small independent timing audits |
| [Validation-audits.csv](Validation-audits.csv) | The validation subset of the timing audit table retained for compatibility |
| [Sources.md](Sources.md), [Novelty.md](Novelty.md) | Search coverage, prior art, claims and limitations |

## Inspect an original source snapshot

[Source-index.json](Source-index.json) maps B1–B20, R0–R2, Q1–Q4 and T1–T2 to immutable local commit IDs and SHA-256 digests. The directory [src](src) contains the experimental modules, the required portion of the inherited runtime, and older versions where a module differed across trials. Use the index for a specific run. Dashboard settings, tests unrelated to the campaign and unreferenced prior experiments are omitted. The reports were integrated separately on top of [the prior report branch at 35ddf0c](https://github.com/SUPERustam/faster_looper/tree/35ddf0c2c9120b33d0819335bf963551a5507aae5b9c9382906901d8eb0ef76f).

```bash
python3 -B materialize.py T1 /tmp/ouro-t1-review
python3 -B materialize.py T2 /tmp/ouro-t2-review
```

Choose new empty destinations. The materializer refuses an existing path and never starts a job. These example directories are for inspection. For JH execution use a fresh, synchronized source directory under the project owner's home, not a scratch source directory. The reconstruction supplies the selected run's plan, its exact Python modules and the launcher. New trials must use a new run ID and output directory. Never replace a completed result.

## JH dependencies for a hardware replication

The JH runner uses the campaign launcher with the project environment, immutable commit ID, unique run ID, experiment name and a clean source snapshot. It uses host and GPU locks, checks the pinned model and the existing preflight manifest, and reserves an entire host for each isolated timing cohort. Full timing, quality and numerical screens have separate configurations in [configs](configs). Hardware reproduction does not use a bundled substitute for the original model.

* Hardware was NVIDIA H100 80 GB HBM3. Software was PyTorch 2.10.0+cu128, Transformers 4.57.1, SciPy 1.15.3, Triton 3.6.0 and NumPy 1.25.2. TF32 matmul was disabled. The project interpreter and environment are pinned in [the launcher](src/campaign/run.sh).
* The model path is `/tmp/Ouro-1.4B`, revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`. The WikiText-2 data root is `/tmp/ouro-anchored-low-rank/data`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Both inputs must already be present. The original model and dataset checks are retained in [the model loader](src/campaign/fast_ouro/model.py) and [the preflight routine](src/campaign/ledger.py).
* JH source snapshots live under `/home/rkhamatyarov/ouro-course-nla`. Persistent job inputs and outputs live under `/opt/search-photo/rkhamatyarov/ouro-course-nla/jobs/<run-id>`. Each plan names the exact prerequisite results. The historical preflight manifest in the sibling advanced campaign is an additional dependency.
* R0 provides calibration and validation traces. R1 provides the independent validation histories. B2 supplies vocabulary orders, B10 the three fitted maps, and B11 the packed heads. Q1–Q3 construct and check their native reference IDs against separate quality trajectories. Q4 uses validation for fault injection. T1 and T2 read the immutable inputs in [Frozen.json](Frozen.json) and Q1–Q3 native references, which are used only for checking outputs. A clean-room regeneration in another environment would need newly recorded dependency IDs, commits and binary hashes. It is a replication, not a byte-identical replay of the archived evidence.
* The first comparison uses the unmodified pilot model from [ouro.py](src/ouro.py) and checks the call semantics, equal parameters, distinct storage and four configured passes [before timing](src/course_nla/frozen_time.py). No model, prompt selection or setup operation has been changed in the exported source.

[Mathematics.md](Mathematics.md) describes the guarantee and its floating-point limits. [Finalists.md](Finalists.md) records the protocol before the held-out comparison.
