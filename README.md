# Ouro anchored low-rank projection pilot

The experiment compares dense gate/up projections, anchor-only reuse, direct low rank, and anchored low rank. Every quality arm executes all four Ouro passes and uses fourth-pass logits. The first pass is dense. Prefill uses native dense projections. During cached decoding, each anchor is local to one forward call and one physical layer, with batch rows preserved across passes. Native attention, the KV cache, SwiGLU, and the down projection still run on the resulting hidden states.

The default fit minimizes squared gate/up projection error with the same objective for direct inputs and first-pass-relative deltas. It uses uncentered FP32 moments and a shared basis per physical layer across passes 2–4. A PCA fit is available as a diagnostic. The fit reports the effective rank when the calibration support is smaller than the requested rank. Projection metrics replay held-out dense states in FP32, while rollout metrics measure error propagation through separately updated caches using the deployment dtype.

## Pass-four decoding results

In the original pilot, dense Ouro scored **9.62** perplexity, anchor-only reuse **18.00**, direct low rank **99.68**, and the anchored low-rank correction **31.76**. Both low-rank results use rank 32. Lower is better.

On one H100, the rank-32 correction on pass four was **1.24–1.93% slower** than dense Ouro across three workloads. Held-out perplexity was **9.62** for dense Ouro and **31.75** for the correction. [Benchmark report, timing plot, and raw measurements](experiments/ouro-pilot/forward/summary.md)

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

The checkpoint and WikiText-2 live under `/tmp`. Traces, prompt IDs and factors live under `runs/<run>/`. The replication driver also writes metrics and plots to the persistent results folder. Use a fresh run directory for each trace collection.

The reference environment used PyTorch 2.10, Transformers 4.57.1 and PyArrow 21. The model loader checks the local weights, code and tokenizer against the files in the proposal's pinned revision. The data downloader uses the public Hugging Face Hub and verifies each split by SHA-256. The three WikiText-2 parquet files total about 7.7 MB. Each prompt and continuation is drawn from one article in the corresponding official split. The default trace writes about 15 GiB of file-backed FP32 arrays. CUDA memory depends on dtype, context length, layer schedule, and batch size.

The benchmark checks the dense logits against the original checkpoint, scores both versions on the same tokens, and measures their paired decode latency.
