# Measurements behind the top ten

[Overview](README.md) · [Every paired comparison](timing.csv) · [Every scored panel](quality.csv) · [Run identifiers](panels.json)

The ordering uses warm latency against the native four-pass implementation under the same conditions. The method numbers refer to the [ranking](top10.csv). Each entry identifies the program in its own session. Several versions reuse the label `static_fused`, so the panel is necessary to identify the actual implementation.

## Panel index

| Panel | H100 index | Warm trials per workload | Order seed | Quality | Timing |
|:---:|---:|---:|---:|---|---|
| A | 1 | 10 | 607 | [Scores](jobs/42cf2dd3-dd78-4963-86aa-8f218fff1f04/result.json) · [Article rows](jobs/42cf2dd3-dd78-4963-86aa-8f218fff1f04/quality_raw.json) | [Summary](jobs/dd3584fb-ec06-4aa8-8a33-a3f2589f3e0b/result.json) · [Raw trials](jobs/dd3584fb-ec06-4aa8-8a33-a3f2589f3e0b/samples.jsonl) |
| B | 3 | 10 | 1871 | [Scores](jobs/214d44aa-227a-4f19-86b9-ba0700646fb9/result.json) · [Article rows](jobs/214d44aa-227a-4f19-86b9-ba0700646fb9/quality_raw.json) | [Summary](jobs/59275fda-22c4-4664-ae7c-2cb7ee405730/result.json) · [Raw trials](jobs/59275fda-22c4-4664-ae7c-2cb7ee405730/samples.jsonl) |
| C | 0 | 10 | 3119 | [Scores](jobs/be3f6e8b-0e4f-435b-9b31-13d9ece59bdb/result.json) · [Article rows](jobs/be3f6e8b-0e4f-435b-9b31-13d9ece59bdb/quality_raw.json) | [Summary](jobs/804c257f-8e79-47d4-9f68-c889a1afcc51/result.json) · [Raw trials](jobs/804c257f-8e79-47d4-9f68-c889a1afcc51/samples.jsonl) |
| D | 0 | 12 | 90173 | [Scores](jobs/19ccea5f-7a8e-428b-b4dc-9fafecda0366/result.json) · [Article rows](jobs/19ccea5f-7a8e-428b-b4dc-9fafecda0366/quality_raw.json) | [Summary](jobs/3f701974-96ff-478f-a76b-298f0f6ffe69/result.json) · [Raw trials](jobs/3f701974-96ff-478f-a76b-298f0f6ffe69/samples.jsonl) |
| E | 2 | 12 | 101123 | [Scores](jobs/7b147824-f0f1-41c6-9eb0-71b15d89f5d5/result.json) · [Article rows](jobs/7b147824-f0f1-41c6-9eb0-71b15d89f5d5/quality_raw.json) | [Summary](jobs/3c8c4cc7-14f1-42e4-9725-7d84448e8ef9/result.json) · [Raw trials](jobs/3c8c4cc7-14f1-42e4-9725-7d84448e8ef9/samples.jsonl) |
| F | 1 | 12 | 210457 | [Scores](jobs/715d1080-ea71-48c9-b6fc-bde9b7b284ca/result.json) · [Article rows](jobs/715d1080-ea71-48c9-b6fc-bde9b7b284ca/quality_raw.json) | [Summary](jobs/aac5d09c-208e-489e-bcd0-1f5936046263/result.json) · [Raw trials](jobs/aac5d09c-208e-489e-bcd0-1f5936046263/samples.jsonl) |
| G | 3 | 12 | 690867 | [Scores](jobs/37c6df43-5c3f-4c77-acff-52a160996850/result.json) · [Article rows](jobs/37c6df43-5c3f-4c77-acff-52a160996850/quality_raw.json) | [Summary](jobs/404dac3d-4caf-43e5-a60b-e427954e5096/result.json) · [Raw trials](jobs/404dac3d-4caf-43e5-a60b-e427954e5096/samples.jsonl) |

The pilot used the [original scores](pilot-reference.csv) and [archived replay](jobs/6e2516e0-2cc7-480c-8975-9ed7ab6ba603/quality_raw.json). It is separate from the 224 fresh articles in A through G. A covers 28 additional test articles and four training-partition articles. B through G each cover 32 training-partition articles. Each fresh article appears in exactly one panel. The same articles can supply multiple timing prompts. Generated token counts include repeats.

Perplexity is the exponential of pooled mean negative log-likelihood. Every article contributes 64 labels. A qualifying program had to match all three per-article columns on its panel. It also needed recorded zero maximum logit and KV differences and matching generated IDs at all three workloads for that panel, including first use. Unscored timing arms remain in the data for comparison. No statistical equivalence margin was used.

The benchmark prefills the first $c$ tokens of a prompt with $c+1$ tokens. The final prompt token starts decoding. Each trial generates 32 predictions per batch row. A repeat with index −1 measures the first request separately. Subsequent randomized orders come in adjacent reversed pairs. Each trial records the generated IDs, time per step, prefill time and CUDA memory. The combined peak includes allocations from other resident arms. The adjusted peak subtracts the estimated retained allocations of those arms. Separate process measurements give a stronger memory estimate for the winner.

Each reported saving is the median of $100(1-t_{candidate}/t_{control})$ across corresponding trials. It may differ from a ratio of printed medians. Intervals use the 2.5th and 97.5th percentiles of 20,000 resampled medians with seed 998. They describe repeats in a session. They do not capture variation across machines or a population of unseen prompts. A single panel has one timing seed. The two-panel ranges in the overview are observed ranges.

The following tables report wall-clock milliseconds per batch step, the paired percentage reduction with its 95% interval, and the total warm request in milliseconds. Control rows and separate first-use times are in [timing.csv](timing.csv).

## Method 1

**Reusable four-pass decoder** (F+G, `portable`). Retain all 96 logical layers, reuse aligned 128-position graph windows, write the prefix directly to the cache and feed the selected token back on the GPU. A failed check triggers replay before returning tokens.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| F | 1 × 512 | 43.817 | 6.962 | 84.10% [84.06, 84.27] | 258.3 |
| F | 1 × 8192 | 44.035 | 9.862 | 77.57% [77.54, 77.72] | 608.8 |
| F | 4 × 512 | 43.990 | 8.987 | 79.56% [79.46, 79.70] | 346.4 |
| G | 1 × 512 | 46.155 | 6.954 | 84.91% [84.85, 84.96] | 259.2 |
| G | 1 × 8192 | 46.193 | 9.851 | 78.69% [78.46, 78.79] | 607.2 |
| G | 4 × 512 | 45.766 | 8.971 | 80.37% [80.32, 80.51] | 345.9 |

## Method 2

**Paired RMS with true-length attention** (F+G, `strong_dynamic`). Fuse adjacent normalization operations across a rounded residual and use a BF16 activation table. The true-length attention path provides a strong control without dummy keys.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| F | 1 × 512 | 43.817 | 7.814 | 82.25% [82.11, 82.28] | 292.4 |
| F | 1 × 8192 | 44.035 | 10.988 | 75.04% [75.00, 75.12] | 723.8 |
| F | 4 × 512 | 43.990 | 9.782 | 77.77% [77.58, 77.90] | 389.8 |
| G | 1 × 512 | 46.155 | 7.810 | 83.05% [82.97, 83.12] | 294.2 |
| G | 1 × 8192 | 46.193 | 10.952 | 76.28% [76.05, 76.40] | 722.8 |
| G | 4 × 512 | 45.766 | 9.738 | 78.72% [78.68, 78.83] | 388.5 |

## Method 3

**Ordered RMS with guarded attention** (D+E, `static_fused`). Combine the matched reduction tree with fixed-size attention and a check for each step. This makes it possible to capture attention inside the graph.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| D | 1 × 512 | 45.788 | 7.608 | 83.40% [83.27, 83.54] | 288.2 |
| D | 1 × 8192 | 45.521 | 10.742 | 76.44% [76.25, 76.64] | 716.7 |
| D | 4 × 512 | 45.728 | 9.442 | 79.35% [79.16, 79.63] | 379.3 |
| E | 1 × 512 | 45.733 | 7.632 | 83.34% [83.21, 83.55] | 288.4 |
| E | 1 × 8192 | 46.154 | 13.508 | 70.79% [70.25, 71.72] | 1245.4 |
| E | 4 × 512 | 45.732 | 11.530 | 74.65% [74.24, 75.08] | 503.2 |

## Method 4

**Ordered RMS with true-length attention** (D+E, `dynamic`). Match the native order of the sum of squares in RMS normalization and explicitly preserve intermediate BF16 rounding. Attention still runs at the actual cache length.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| D | 1 × 512 | 45.788 | 8.336 | 81.85% [81.67, 82.00] | 310.9 |
| D | 1 × 8192 | 45.521 | 11.472 | 74.81% [74.63, 75.01] | 739.0 |
| D | 4 × 512 | 45.728 | 10.163 | 77.78% [77.55, 77.91] | 402.3 |
| E | 1 × 512 | 45.733 | 8.283 | 81.89% [81.77, 82.23] | 309.5 |
| E | 1 × 8192 | 46.154 | 13.729 | 70.13% [69.22, 71.80] | 1140.7 |
| E | 4 × 512 | 45.732 | 12.056 | 73.55% [72.40, 76.60] | 510.1 |

## Method 5

**Fixed window with guarded KV writes** (C, `static_fused`). Fill unused positions with keys whose attention scores are very low. A fused update checks the score separation while writing the live key and value.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| C | 1 × 512 | 43.634 | 14.233 | 67.42% [67.29, 67.48] | 497.6 |
| C | 1 × 8192 | 44.399 | 17.557 | 60.40% [59.88, 60.88] | 935.0 |
| C | 4 × 512 | 43.652 | 16.940 | 61.20% [61.09, 61.39] | 618.8 |

## Method 6

**Pass-indexed KV storage** (B, `bank`). Reserve a block of addresses for each pass and write only the new key and value. The growing prefix stays in place.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| B | 1 × 512 | 47.648 | 16.387 | 65.61% [65.38, 66.00] | 570.6 |
| B | 1 × 8192 | 48.121 | 19.669 | 59.14% [58.69, 59.76] | 1002.4 |
| B | 4 × 512 | 47.816 | 18.247 | 61.83% [61.78, 62.00] | 660.7 |

## Method 7

**Packed projections and indexed KV** (B+C, `compact`). Combine the indexed cache with row-packed projections for single streams and a precomputed rotary permutation. The batch-four route keeps separate projections.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| B | 1 × 512 | 47.648 | 15.347 | 67.80% [67.65, 68.12] | 537.6 |
| B | 1 × 8192 | 48.121 | 18.613 | 61.31% [60.92, 61.94] | 968.5 |
| B | 4 × 512 | 47.816 | 18.156 | 62.05% [61.95, 62.15] | 658.0 |
| C | 1 × 512 | 43.634 | 15.346 | 64.85% [64.73, 65.03] | 533.6 |
| C | 1 × 8192 | 44.399 | 18.644 | 58.01% [57.40, 58.45] | 969.4 |
| C | 4 × 512 | 43.652 | 18.156 | 58.45% [58.28, 58.67] | 657.7 |

## Method 8

**Cyclic layer transitions** (A+B, `cycle`). Join the end of one layer to the beginning of the next. The 24 physical layers form a repeating sequence of transitions across four passes.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| A | 1 × 512 | 41.738 | 16.985 | 59.28% [59.19, 59.35] | 583.9 |
| A | 1 × 8192 | 41.908 | 24.672 | 41.13% [41.04, 41.44] | 1162.0 |
| A | 4 × 512 | 41.860 | 19.828 | 52.63% [52.53, 52.75] | 710.7 |
| B | 1 × 512 | 47.648 | 16.764 | 64.84% [64.66, 65.19] | 582.6 |
| B | 1 × 8192 | 48.121 | 24.355 | 49.39% [48.87, 50.19] | 1152.3 |
| B | 4 × 512 | 47.816 | 19.787 | 58.60% [58.54, 58.81] | 710.4 |

## Method 9

**Shared layer graphs** (A, `shared`). Capture the fixed parts of a layer once and reuse them over four passes. Attention still sees the true prefix length.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| A | 1 × 512 | 41.738 | 17.847 | 57.21% [57.14, 57.30] | 611.0 |
| A | 1 × 8192 | 41.908 | 25.532 | 39.07% [38.98, 39.41] | 1189.5 |
| A | 4 × 512 | 41.860 | 20.754 | 50.41% [50.26, 50.53] | 740.3 |

## Method 10

**Direct four-pass execution** (A, `eager`). Call projections, rotation and normalization directly. This tests how much latency comes from framework dispatch before introducing graph replay.

| Panel | Batch × context | Native 4 ms | Method ms | Saving vs 4 | Request ms |
|:---:|:---:|---:|---:|---:|---:|
| A | 1 × 512 | 41.738 | 34.123 | 18.20% [18.07, 18.33] | 1132.5 |
| A | 1 × 8192 | 41.908 | 34.503 | 17.81% [17.31, 17.92] | 1476.5 |
| A | 4 × 512 | 41.860 | 34.318 | 17.98% [17.88, 18.42] | 1174.4 |
