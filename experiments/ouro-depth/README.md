# Ouro-1.4B · ranked four-pass decoding on H100

**Fused ranked first.** Relative to the [reusable four-pass decoder](../ouro-nla/METHODS.md#method-1), it saved **37.65% per warm decode step** and **35.60% per warm request** on average. At 1×512, a 32-step request took **119.7 ms** with Fused, **247.8 ms** with reusable and **1,479.4 ms** with native Ouro. The score and cache audits found no differences on the tested examples.

The main gain came from doing useful work for several token positions in the same weight multiplication. Early passes propose the next input. Only the fourth pass can emit a token. The final change combined bookkeeping after the output projection and gave a much smaller improvement. At batch four the top two versions run the same code.

[Ranked CSV](ranking.csv) · [Methods and paired controls](METHODS.md) · [Exploratory results](SCREENS.md) · [All 121 runs](tables/run-index.csv) · [Offline verification](verify.py)

## Best to worst by decode latency saved

Each cell is the median percentage saved within matched pairs against reusable. Mean saved gives each of the three workloads equal weight. A step advances the **whole batch**. Higher percentages are better.

| Rank | Decoder | 1×512 | 1×8192 | 4×512 | Mean saved |
|---:|:---|---:|---:|---:|---:|
| 1 | Fused | 50.62% | 33.82% | 28.52% | **37.65%** |
| 2 | Hybrid | 50.07% | 33.31% | 28.66% | **37.35%** |
| 3 | Pooled | 37.67% | 25.81% | 26.87% | **30.12%** |
| 4 | Combined | 37.48% | 25.53% | 27.10% | **30.03%** |
| 5 | Adaptive | 36.75% | 20.09% | 24.50% | **27.11%** |
| 6 | Fixed | 36.95% | 19.44% | 20.78% | **25.73%** |

**Fused** combines routing and state updates in **Hybrid**. Hybrid uses up to four positions at batch one and selectively restores rows at batch four. **Pooled** shares resources across CUDA graph captures. **Combined** joins two-position decoding with prefill that writes the required keys and values directly. **Adaptive** revises the second-pass prediction after pass three. **Fixed** keeps the initial guess.

## Best to worst by full request latency saved

| Rank | Decoder | 1×512 | 1×8192 | 4×512 | Mean saved |
|---:|:---|---:|---:|---:|---:|
| 1 | Fused | 52.31% | 25.39% | 29.10% | **35.60%** |
| 2 | Hybrid | 50.90% | 25.52% | 29.18% | **35.20%** |
| 3 | Combined | 40.39% | 21.14% | 27.83% | **29.78%** |
| 4 | Pooled | 39.92% | 21.17% | 27.97% | **29.69%** |
| 5 | Adaptive | 31.48% | 10.26% | 20.44% | **20.73%** |
| 6 | Fixed | 31.62% | 9.98% | 17.08% | **19.56%** |

Full requests include prefill, 32 greedy generation steps, checks, any repairs and copying the generated IDs to the host. Pooled and Combined swap places between rankings. Their gaps are below 0.1 percentage point on both measures. The ranks describe point estimates across separate runs. Use [same-run controls](METHODS.md#what-each-change-bought) to judge small differences.

## Fused against both four-pass baselines

Times are medians. Brackets give pointwise 95% bootstrap intervals for paired percentage savings. Ratios of the displayed medians can differ from the median of the individual ratios.

### Decode time per batched step

| Batch × prefix | Fused ms | Reusable ms | Native ms | Saved vs reusable | Saved vs native |
|:---|---:|---:|---:|---:|---:|
| 1×512 | 3.241 | 6.581 | 44.670 | 50.62% [46.63, 54.18] | 92.87% [92.17, 93.33] |
| 1×8192 | 6.278 | 9.492 | 43.209 | 33.82% [31.98, 36.48] | 85.50% [85.08, 86.09] |
| 4×512 | 6.063 | 8.483 | 45.567 | 28.52% [27.20, 30.56] | 86.80% [86.51, 87.17] |

### Uninterrupted request time

| Batch × prefix | Fused ms | Reusable ms | Native ms | Saved vs reusable | Saved vs native |
|:---|---:|---:|---:|---:|---:|
| 1×512 | 119.673 | 247.767 | 1479.362 | 52.31% [48.46, 55.34] | 92.04% [91.40, 92.53] |
| 1×8192 | 448.785 | 597.207 | 1747.305 | 25.39% [24.46, 26.52] | 74.29% [74.11, 74.66] |
| 4×512 | 234.575 | 329.861 | 1509.921 | 29.10% [27.83, 30.56] | 84.46% [84.23, 84.77] |

Fused beat both baselines in all **96 decode pairs** and **288 full-request pairs** across the three workloads. In direct comparisons with Hybrid, the additional full-request savings were **0.956%**, **0.201%** and **0.036%** in workload order. The long-context estimate depended on execution order. The batch-four comparison used identical implementations and its interval included zero.

[All paired effects, order and sensitivity checks](tables/paired.csv) · [Per-arm latency, tails and prefill](tables/latency.csv) · [Individual timing blocks](tables/blocks.csv)

## Scores, IDs and fallback

| Batch × prefix | Targets | Native and Fused NLL | Perplexity | Changed top-1 IDs | Changed greedy IDs |
|:---|---:|---:|---:|---:|---:|
| 1×512 | 1,024 | 1.982450 | 7.2605 | 0 | 0 / 256 |
| 1×8192 | 1,024 | 1.955080 | 7.0645 | 0 | 0 / 256 |
| 4×512 | 1,024 | 1.982561 | 7.2613 | 0 | 0 / 256 |

- **Scores and live cache.** Fused matched native negative log likelihood (NLL), every inspected logit and every live key/value (KV) word. The same 32 articles supplied 32 target positions each, repeated across shapes. Panel B contains 29 test and three validation articles. The greedy checks used eight rows per shape. The two earliest versions used a different panel. Compare each version with native on its own panel.
- **Timing IDs.** All 24,576 emitted ID comparisons for Fused matched native, including repeated prompts and separate decode measurements. No ordinary timing or quality request required a fallback. Speculative corrections stay in the normal path.
- **Recovery.** Forcing a wrong guess and forcing a guard rejection both preserved outputs on every shape. In a separate stress test, 105 requests included 42 deliberate restarts. All 6,720 IDs, final scores and live KV matched. The test checked intermediate logits on paths that completed without a restart.

These are finite checks on a fixed model, dtype, device and generation length. The [earlier full test-stream evaluation](../ouro-advanced-nla/README.md) covered the projected decoder. Its coverage does not extend to these six versions.

[All six audits](tables/quality.csv) · [Scored groups](tables/score-groups.csv) · [Stress and recovery](tables/stress.csv)

## Setup and memory

Separate single-implementation processes measured startup after loading the checkpoint. Setup includes packing, table preparation and the first build where applicable. The first request used 1×512. Each process built each shape three times and replayed five warm requests per build. The shape columns show the maximum warm allocation reported by PyTorch. The final column includes setup across all shapes.

| Decoder | Setup ms | First request ms | 1×512 MiB | 1×8192 MiB | 4×512 MiB | Peak incl. build MiB |
|:---|---:|---:|---:|---:|---:|---:|
| Fused | 1,052.8 | 114.0 | 3,178.7 | 8,942.9 | 4,403.2 | 9,640.9 |
| Hybrid | 1,053.5 | 116.1 | 3,178.7 | 8,942.9 | 4,403.2 | 9,640.9 |
| Pooled | 1,058.8 | 147.6 | 3,177.2 | 8,941.4 | 4,402.5 | 9,639.4 |
| Combined | 1,005.6 | 147.1 | 3,657.2 | 9,485.4 | 4,818.5 | 10,183.4 |
| Adaptive | 944.1 | 187.7 | 3,463.6 | 9,717.3 | 4,748.1 | 9,717.3 |
| Fixed | 881.8 | 187.0 | 3,463.5 | 9,717.2 | 4,747.7 | 9,717.2 |
| Serial | 955.4 | 234.3 | 3,656.9 | 9,485.1 | 4,817.3 | 10,183.1 |
| Reusable | 867.4 | 280.1 | 3,535.4 | 9,789.1 | 5,035.3 | 9,789.1 |
| Native | 0.0 | 1,774.2 | 3,195.7 | 9,404.9 | 4,426.7 | 9,404.9 |

Fused needed **185.4 ms** more setup than reusable in this sequence. Its peak allocation including setup was **148.2 MiB lower**. Its process reserved up to **10,074 MiB** and retained **32 MiB** above the common allocation after teardown. Startup measurements are unpaired and allow existing compiler caches. They exclude model loading. Blank reservation fields in the [81 build records](tables/startup-memory.csv) indicate unavailable counters.

## How to read the evidence

1. **Hardware and inputs.** Each timing block ran on one JH H100 80 GB with exclusive use of that device. Other cards could be active on the same host. The benchmark used BF16, a resident model, unpadded input IDs on the device and a fixed prefix plus one seed token. No training was involved.
2. **Matching.** Each workload used 32 disjoint prompt groups from the WikiText-2 training split. The six versions reused those groups. Each group ran three times for uninterrupted requests, with all 24 four-arm orders represented once in each of four cycles. A separate 32-block run balanced all four arm positions for decode timing.
3. **Measurement.** The decode metric subtracts the separately timed, synchronized prefill from request wall time and divides by 32. It includes remaining host and device work. The uninterrupted measurement has no timing barrier between prefill and generation. Setup, tokenization and model loading are separate.
4. **Uncertainty.** For each block compute `100 × (1 − candidate / reference)`. Take the median within a workload and endpoint. Resample 32 prompt groups with replacement 20,000 times, preserving repeats. Use the 2.5th and 97.5th percentiles. Intervals describe prompts within one run and exclude run-to-run and machine variation. The rankings are descriptive, with no adjustment for method selection.

## Recheck locally

From this directory, run `python3 verify.py` with Python 3 and NumPy. It verifies [checksums](SHA256SUMS), rebuilds the paired estimates and rankings from 2,688 blocks, and checks the recorded score, fallback and memory summaries. No GPU or checkpoint is required. The package uses hashes and counts for inputs and outputs. The verifier cannot independently regenerate predictions from those hashes.

The [run index](tables/run-index.csv) covers this follow-up, including 111 completed runs and 10 failed attempts. It separates complete comparisons, shorter screens, diagnostics, recovery tests and setup measurements. The [earlier advanced NLA report](../ouro-advanced-nla/README.md) and [original reusable decoder study](../ouro-nla/README.md) retain their own protocols and rankings.
