# Ouro-1.4B decoding on H100

**The reusable four-pass decoder reduced warm decode latency by 77.57–84.91%** against original four-pass Ouro. It matched the original WikiText-2 pilot on all 2,048 predictions and on every article score. The comparison covered three workloads on two separate H100s. With one prompt prefill and 32 generated steps, the warm request reduction was **65.78–82.87%**. The target was 10%.

[Top ten CSV](top10.csv) · [Paired timings](timing.csv) · [Dataset scores](quality.csv) · [All 129 attempts](EXPERIMENTS.md) · [Run ledger](experiments.csv) · [Verify offline](verify.py)

## Ten implementations that preserved the measured scores

To qualify, a four-pass program had to match native perplexity, accuracy and top-token predictions on the same articles, show zero measured logit and active key/value (KV) drift, and match generated IDs in isolated timing at all three workloads. The ranking uses the **smallest paired median latency reduction** observed for that program across its eligible workloads and panels. Each cell shows the range of those medians across panels, or one value for one panel.

| Rank | Implementation | Panels | 1 × 512 | 1 × 8192 | 4 × 512 | Matching generated IDs |
|---:|---|:---:|---:|---:|---:|---:|
| 1 | [Reusable four-pass decoder](METHODS.md#method-1) | F+G | 84.10–84.91% | 77.57–78.69% | 79.56–80.37% | 4,608 |
| 2 | [Paired RMS with true-length attention](METHODS.md#method-2) | F+G | 82.25–83.05% | 75.04–76.28% | 77.77–78.72% | 4,608 |
| 3 | [Ordered RMS with guarded attention](METHODS.md#method-3) | D+E | 83.34–83.40% | 70.79–76.44% | 74.65–79.35% | 4,608 |
| 4 | [Ordered RMS with true-length attention](METHODS.md#method-4) | D+E | 81.85–81.89% | 70.13–74.81% | 73.55–77.78% | 4,608 |
| 5 | [Fixed window with guarded KV writes](METHODS.md#method-5) | C | 67.42% | 60.40% | 61.20% | 1,920 |
| 6 | [Pass-indexed KV storage](METHODS.md#method-6) | B | 65.61% | 59.14% | 61.83% | 1,920 |
| 7 | [Packed projections and indexed KV](METHODS.md#method-7) | B+C | 64.85–67.80% | 58.01–61.31% | 58.45–62.05% | 3,840 |
| 8 | [Cyclic layer transitions](METHODS.md#method-8) | A+B | 59.28–64.84% | 41.13–49.39% | 52.63–58.60% | 3,840 |
| 9 | [Shared layer graphs](METHODS.md#method-9) | A | 57.21% | 39.07% | 50.41% | 1,920 |
| 10 | [Direct four-pass execution](METHODS.md#method-10) | A | 18.20% | 17.81% | 17.98% | 1,920 |

Each percentage compares the **whole implementation** with the native four-pass loop in that session. The methods share optimizations, so adding their savings would double count work. Panels use different articles, hardware or both. A method measured twice has two opportunities to record a lower minimum. A small rank difference across panels does not establish a head-to-head win.

**Only the top-ranked implementation also reproduced the archived pilot in a separate replay.** The other nine matched their own four-pass controls on fresh panels. A separate fixed 32-step program was slightly faster in the last two timing sessions and matched their generated IDs. It lacked its own corresponding article scores, so it remains outside this ranking.

## Did the dataset scores change?

For the reusable decoder, every paired article had the same negative log-likelihood sum, correct count and agreement count as four passes. The maximum measured difference in logits and active KV values was zero. Lower perplexity is better. Accuracy is the fraction of correct next tokens. Agreement measures whether the model picked the same token as native four-pass Ouro.

| Panel | Native 4 and reusable PPL | Accuracy for both | Agreement | Plain 3 PPL | Plain 3 accuracy |
|---|---:|---:|---:|---:|---:|
| [Original pilot](jobs/6e2516e0-2cc7-480c-8975-9ed7ab6ba603/result.json) | 9.618103 | 52.0508% | 100% | 10.301358 | 50.8789% |
| [Fresh F](jobs/715d1080-ea71-48c9-b6fc-bde9b7b284ca/result.json) | 8.737379 | 52.6367% | 100% | 9.363999 | 52.0996% |
| [Fresh G](jobs/37c6df43-5c3f-4c77-acff-52a160996850/result.json) | 8.250658 | 53.0762% | 100% | 8.731248 | 52.9785% |

Each panel contains 32 articles with 128 tokens of prefill and 64 scored labels per article. The historical pilot used batch eight. The additional F and G panels each used batch one for four articles and batch four for the remaining 28. They contain 64 distinct WikiText-2 raw training-partition articles held out of campaign fitting and selection. Model pretraining exposure is unknown. The [full-stream check](jobs/069b7b9d-7477-4718-af3d-e52982843294/groups.json) ended after one of 75 groups. The pilot score covers the stated sample only.

## Latency of the reusable decoder

Values are milliseconds per generated step for the whole batch. A batch of four yields four tokens per step. Brackets give 95% paired bootstrap intervals for the reduction against native four passes. The last column includes prompt prefill. The [timing CSV](timing.csv) includes throughput, both controls, first use, memory estimates and intervals for every arm.

| Panel | Batch × context | Native 4 | Plain 3 | Reusable 4 | Saving vs 4 | Saving vs 3 | Request saving vs 4 |
|:---:|:---:|---:|---:|---:|---:|---:|---:|
| [F](jobs/aac5d09c-208e-489e-bcd0-1f5936046263/result.json) | 1 × 512 | 43.817 | 32.847 | 6.962 | 84.10% [84.06, 84.27] | 78.86% | 82.13% |
| [F](jobs/aac5d09c-208e-489e-bcd0-1f5936046263/result.json) | 1 × 8192 | 44.035 | 33.070 | 9.862 | 77.57% [77.54, 77.72] | 70.14% | 65.78% |
| [F](jobs/aac5d09c-208e-489e-bcd0-1f5936046263/result.json) | 4 × 512 | 43.990 | 33.061 | 8.987 | 79.56% [79.46, 79.70] | 72.82% | 76.64% |
| [G](jobs/404dac3d-4caf-43e5-a60b-e427954e5096/result.json) | 1 × 512 | 46.155 | 34.557 | 6.954 | 84.91% [84.85, 84.96] | 79.88% | 82.87% |
| [G](jobs/404dac3d-4caf-43e5-a60b-e427954e5096/result.json) | 1 × 8192 | 46.193 | 34.934 | 9.851 | 78.69% [78.46, 78.79] | 71.83% | 67.21% |
| [G](jobs/404dac3d-4caf-43e5-a60b-e427954e5096/result.json) | 4 × 512 | 45.766 | 34.345 | 8.971 | 80.37% [80.32, 80.51] | 73.89% | 77.57% |

For each repeat, every method received identical inputs and used real KV caches. The measurement charged cache updates, guards, greedy selection, generated output collection and any fallback. The reusable path recorded no fallbacks in the isolated trials. Model loading and tokenization are excluded. The first request per shape is recorded separately. One-time packing took about 44–45 ms. A warm median assumes that compiled kernels and graphs can be reused.

**First use and memory.** With a warm compiler cache but no resident graphs, a [fresh process](jobs/2e8a020d-7979-4d6a-8690-333c8270c38d/result.json) took 1.08 s for its first 1 × 512 request against 1.45 s native. An [earlier build with no compiler cache](jobs/1cdf7316-f3ad-4c68-b52a-648ade00c613/result.json) took 2.49 s against 1.50 s native. In the separate fresh-process test, peak allocated memory for the reusable path was 3,311, 9,565 and 4,907 MiB across the three workloads, respectively. That was 116, 128 and 416 MiB above native four passes. Driver allocations are outside these measurements.

## What made the difference?

The strongest result came from executing all four passes more efficiently. The decoder shares captured GPU work, writes directly to cache slots, preserves BF16 rounding and keeps token selection on the device. A separate comparison changed just the attention schedule on top of matched optimized operators. The guarded version saved **6.41–8.98%** against true-length attention in [F](jobs/aac5d09c-208e-489e-bcd0-1f5936046263/result.json) and [G](jobs/404dac3d-4caf-43e5-a60b-e427954e5096/result.json). This narrower comparison includes the change in graph boundaries.

For each query, the guard writes a key pointing in the opposite direction into unused positions of the final attention tile. With score gap $d$ to a live key, the total softmax mass of $r$ unused positions is at most $r\exp(-d)$ in real arithmetic. The implementation checks a finite gap above 256 after allowing for rounding. A rejected window triggers recomputation from the intact prefix. This bound alone cannot guarantee floating-point equality. [Tile boundaries](jobs/a431fd36-8595-4378-8aad-656848e5b22c/result.json), [ordinary masking](jobs/549fd380-49c2-4cc8-bbfd-3e5404a8c32c/result.json) and [forced failures](jobs/04d2f3de-aa1a-45fb-8da3-2e516279ffa9/result.json) were tested separately. The observations apply to the software, hardware and inputs tested. No priority claim is made.

The initial alternatives tried to predict or skip the fourth update. A [rank-512 residual basis](jobs/80a8db52-c013-4981-8b04-ecd02b6ace04/result.json) captured 51% of validation update energy with oracle coefficients. Predicted coefficients lost that benefit. [Norm bounds](jobs/d55e8406-4987-4506-bda3-ab8fca7f9d46/result.json) certified zero of 2,048 decisions. A [masked three-pass draft](jobs/3ea67533-2a4f-4597-ae21-665eda0d04cf/result.json) still changed 60 of 432 generated positions. The best fitted three-pass correction improved perplexity over plain three passes on F and G but remained worse than four. See the [complete experiment guide](EXPERIMENTS.md) for all measured alternatives.

## Reproduce the analysis

From this directory, install NumPy in a Python 3 environment and run the offline check.

```sh
python3 verify.py
```

The script verifies the 129 ledger entries, checks each stored evidence digest, compares article scores and generated IDs, and recomputes paired savings, intervals and ranks. Use `python3 verify.py --write` to regenerate the three derived CSV files. No GPU, checkpoint, network or article text is needed. The [measurement notes](METHODS.md) map each ranked implementation to the logged name, article data and timing samples.

This results archive contains the reported measurements and analysis code. Run IDs and commit hashes in the ledger identify the original experiment snapshots. The archive excludes GPU worker branches, model weights, training text, raw input prompts, machine UUIDs and host logs. Files named `samples.jsonl` contain the generated token IDs used to check greedy decoding.

The measured model was ByteDance/Ouro-1.4B revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` on WikiText-2 raw revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The runtime used H100 80 GB HBM3, PyTorch 2.10.0+cu128, Transformers 4.57.1, BF16 and scaled dot-product attention. The baseline revision of this repository was `68b1a8e`.
