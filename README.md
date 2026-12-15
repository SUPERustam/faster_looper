# Ouro anchored low-rank projection pilot

## Ranked four-pass results on H100

**Fused Hybrid** saved **37.65% per warm decode step** and **35.60% per warm request** against the reusable Ouro-1.4B decoder. It shares weight multiplications across token positions and emits only fourth-pass predictions. On the tested panels, logits, live KV cache entries and generated IDs matched native four-pass Ouro.

The table ranks the six fully evaluated versions by mean decode time saved. The three workload columns show paired decode savings. Each workload has equal weight. Full requests include prefill and 32 generated steps.

| Rank | Decoder | 1×512 | 1×8192 | 4×512 | Mean decode | Mean request |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | Fused | 50.62% | 33.82% | 28.52% | **37.65%** | **35.60%** |
| 2 | Hybrid | 50.07% | 33.31% | 28.66% | 37.35% | 35.20% |
| 3 | Pooled | 37.67% | 25.81% | 26.87% | 30.12% | 29.69% |
| 4 | Combined | 37.48% | 25.53% | 27.10% | 30.03% | 29.78% |
| 5 | Adaptive | 36.75% | 20.09% | 24.50% | 27.11% | 20.73% |
| 6 | Fixed | 36.95% | 19.44% | 20.78% | 25.73% | 19.56% |

Fused and Hybrid use the same implementation at batch four. The [ranked report](experiments/ouro-depth/README.md) includes native and reusable times, uncertainty, quality, fallback, setup and memory. The [methods report](experiments/ouro-depth/METHODS.md) separates the incremental gains from the two-position baseline and the Richardson and Chebyshev results.

[Ranked CSV](experiments/ouro-depth/ranking.csv) · [40 ranked screens and exclusions](experiments/ouro-depth/SCREENS.md) · [All 121 follow-up runs](experiments/ouro-depth/tables/run-index.csv) · [Offline verification](experiments/ouro-depth/verify.py) · [Earlier advanced NLA report](experiments/ouro-advanced-nla/README.md)

## Earlier reusable decoder results

The [ten leading four-pass implementations](experiments/ouro-nla/README.md) preserved native scores on their matched WikiText-2 panels. The reusable decoder also reproduced all 32 original pilot articles. It reduced warm decode latency by **77.57–84.91%** against native four-pass Ouro across three workloads on two H100s. Including prompt processing and 32 generated steps, the reduction was **65.78–82.87%**. The report separates these measurements from first-use costs.

[Ranked results](experiments/ouro-nla/top10.csv) · [Article scores](experiments/ouro-nla/quality.csv) · [All 129 attempts](experiments/ouro-nla/EXPERIMENTS.md) · [Offline verification](experiments/ouro-nla/verify.py)

## Original projection pilot

The experiment compares dense gate/up projections, anchor-only reuse, direct low rank, and anchored low rank. Every projection arm executes all four Ouro passes and uses fourth-pass logits. The first pass is dense. Prefill uses native dense projections. During cached decoding, each anchor is local to one forward call and one physical layer, with batch rows preserved across passes. Native attention, the KV cache, SwiGLU, and the down projection still run on the resulting hidden states.

The default fit minimizes squared gate/up projection error with the same objective for direct inputs and first-pass-relative deltas. It uses uncentered FP32 moments and a shared basis per physical layer across passes 2–4. A PCA fit is available as a diagnostic. The fit reports the effective rank when the calibration support is smaller than the requested rank. Projection metrics replay held-out dense states in FP32, while rollout metrics measure error propagation through separately updated caches using the deployment dtype.

## Pass-four decoding results

On 2,048 held-out WikiText-2 predictions, original Ouro scored **9.62** perplexity and anchor-only reuse scored **18.00**. Rank 1024 was the first tested rank where both low-rank variants beat reuse. Direct low rank scored **15.60** and anchored correction scored **16.19**. Direct rank 1024 was **0.84–1.18% slower** than native Ouro; anchor-only reuse was **0.14–0.57% faster** by median paired latency and reduced accuracy from **52.05% to 43.51%**. The report lists both methods at ranks 32, 64, 128, 256, 512, and 1024, and measures H100 decode latency against original Ouro for every method and rank. [Full rank sweep, timing plots, and raw measurements](experiments/ouro-pilot/forward/summary.md)

The December 13 per-pass fit and cached offset scored **21.45** perplexity at rank 1024 and took **3.29–3.71% longer** than native BF16 Ouro. Running three dense passes took **24.60–24.98% less time** and scored **10.30**. The report includes the paired speed and quality controls, small LAMBADA task, packed INT4 results, memory, projection spectra and measured latency ceiling. [December 13 method results](experiments/ouro-pilot/nla-dec13/summary.md)

## Predicting the fourth pass

The fourth-pass oracle recovered 11.8% of the fourth hidden-state update’s energy from the two previous updates. A fixed extrapolation ran with 24.9–25.1% lower H100 decode latency than four passes and scored 10.285 test perplexity. Ordinary three-pass Ouro scored 10.301 and four-pass Ouro scored 9.618. [Fourth-pass oracle, test scores and latency](experiments/ouro-pilot/loop-oracle/summary.md)

`python3 loop_oracle.py --run "$run" --data "$data" --states "$run/loop-oracle-states" --out "$out"` reads the saved pilot prompts and writes pass-boundary states and metrics to fresh directories. Set `run` to an existing pilot run, `data` to its WikiText-2 data directory and `out` to a new persistent results directory. Generate the report with `python3 report_oracle.py "$out"` after timing completes.

## Run the experiment

```bash
cd faster_looper
export PYTHONDONTWRITEBYTECODE=1
PY=python3
# From an environment with PyTorch, Transformers, PyArrow, NumPy and Matplotlib installed:
"$PY" -c 'from huggingface_hub import snapshot_download; snapshot_download("ByteDance/Ouro-1.4B", revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1", local_dir="/tmp/Ouro-1.4B")'

"$PY" pilot.py fetch-data
"$PY" check.py --model /tmp/Ouro-1.4B

"$PY" pilot.py trace --run runs/pilot
"$PY" pilot.py fit --run runs/pilot --ranks 32 --fit-name weighted-forward
"$PY" forward_benchmark.py --data /tmp/ouro-anchored-low-rank/data --run runs/pilot --fit-name weighted-forward --out results/forward
"$PY" plot_forward.py results/forward
```

To reproduce the higher-rank runs, use the same calibration traces and set the rank and fit directory together. Run this for each desired rank.

```bash
rank=1024
fit="weighted-forward-r$rank"
"$PY" pilot.py fit --run runs/pilot --ranks "$rank" --fit-name "$fit"
"$PY" pilot.py rollout --run runs/pilot --fit-name "$fit" --ranks "$rank" --passes 4 --split test --batch-size 8 --label "test-pass4-r$rank"
"$PY" forward_benchmark.py --data /tmp/ouro-anchored-low-rank/data --run runs/pilot --fit-name "$fit" --rank "$rank" --out "results/forward-r$rank"
cp "runs/pilot/test-pass4-r$rank.csv" "results/forward-r$rank/rollout.csv"
cp "runs/pilot/test-pass4-r$rank.json" "results/forward-r$rank/rollout.json"
cp "runs/pilot/$fit/fit.json" "results/forward-r$rank/fit.json"
"$PY" plot_forward.py "results/forward-r$rank"
```

For the combined speed and quality sweep, fit rank 1024 once and use its ordered factor prefixes at all six ranks. For the December 13 run, use the same persistent trace directory and a separate directory for the new per-pass bases.

```bash
data=/tmp/ouro-anchored-low-rank/data
run=runs/pilot
"$PY" speed_quality.py --data "$data" --run "$run" --fit-name weighted-forward-r1024 --out results/speed-quality
"$PY" report_experiments.py results/speed-quality
"$PY" nla_fit.py --run "$run" --out results/nla-dec13 --bases "$run/nla-dec13-bases"
# Supply the pinned English LAMBADA file (SHA-256 is checked by the evaluator).
"$PY" nla_evaluate.py --run "$run" --out results/nla-dec13 --bases "$run/nla-dec13-bases" --data "$data" --lambada "$LAMBADA_JSONL"
"$PY" nla_evaluate.py --extra-ranks --run "$run" --out results/nla-dec13 --bases "$run/nla-dec13-bases" --data "$data" --lambada "$LAMBADA_JSONL"
"$PY" report_experiments.py results/nla-dec13
```

The checkpoint and WikiText-2 live under `/tmp`. Traces, prompt IDs and factors live under `runs/<run>/`. The replication driver also writes metrics and plots to the persistent results folder. Use a fresh run directory for each trace collection.

The reference environment used PyTorch 2.10, Transformers 4.57.1 and PyArrow 21. The model loader checks the local weights, code and tokenizer against the files in the proposal's pinned revision. The data downloader uses the public Hugging Face Hub and verifies each split by SHA-256. The three WikiText-2 parquet files total about 7.7 MB. Each prompt and continuation is drawn from one article in the corresponding official split. The default trace writes about 15 GiB of file-backed FP32 arrays. CUDA memory depends on dtype, context length, layer schedule, and batch size.

The benchmark checks the dense logits against the original checkpoint, scores both versions on the same tokens, and measures their paired decode latency.
