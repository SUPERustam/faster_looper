# E07 · Projection weighting

**Which discarded directions matter to W?**

Input variance can underestimate output importance. A low-energy direction with high gain under W may dominate the error.

![Samples z → Moment C → Whiten support. Weight W → Truncate WC½ → Undo whitening.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Use the same rounded first-pass deltas, calibration split, and model-weight dtype as E06. Project the calibration deltas through the stacked gate/up weight matrix $W$. Use block power iteration to approximate the leading left singular directions $Q$ of those projected deltas. Precompute $Q^TW$ and evaluate $Q(Q^TW\Delta x_t)$ at decode time. The skeleton variant uses the same runtime formula with $Q$ constructed by pivoting among projected calibration columns.

The diagram shows the covariance-based derivation of the output-weighted objective. The early low-precision pilot fits directly in projected output space and uses no covariance eigenvalue cutoff.

## How to interpret the result

Compare input PCA, output-weighted fitting, and the skeleton variant at matched ranks on identical held-out tokens. Measure local projection error, next-token KL and perplexity after rollout, and paired decode latency.

## First Kaggle screen

Two Kaggle jobs compare direct and anchored output-weighted factors. The anchored job also tests a skeleton basis built from projected calibration columns. Compare latency against the dense control within each notebook. The shared screen uses 16 calibration, 8 validation and 8 test articles and times 32 decoded steps at batch one after 512 prompt tokens.

## Evidence

The first screen used one Tesla T4 in BF16. Dense median decode time was 125.95 ms/token at batch one after 512 cached tokens. Quality was evaluated on 128 held-out WikiText-2 tokens. Latency came from five matched 32-token rounds after two warm-ups.

| Candidate | Rank | Median decode (ms/token) | Held-out perplexity |
|---|---:|---:|---:|
| Dense | — | 125.95 | 11.59 |
| Anchor only | 0 | 122.03 | 107.51 |
| Anchored PCA | 32 | 148.55 | 474.38 |
| Anchored output weighting | 32 | 148.13 | 1,180.92 |
| Anchored skeleton | 32 | 149.10 | 837.66 |

![Projection error and quality versus latency](../../runs/ouro-decode-0c32aac3ef/anchored-comparison.svg)

*Left shows median relative RMS across 72 layer/pass cells at each rank. Right shows mean next-token KL over 128 held-out tokens. The dashed line marks dense latency. This is one GPU session and one seed.*

Across ranks 32, 128 and 256, all nine corrections ran 17.2–18.6% slower than the dense control. The output-weighted rank-256 fit had the lowest median local projection error (0.465). Rank-32 PCA gave the lowest end-to-end perplexity among the corrections. A dense-state projection error cannot account for changes that accumulate during autoregressive decoding. This benchmark does not isolate the runtime cost of the residual threshold or any other single operation.

[Raw timing](../../runs/ouro-decode-0c32aac3ef/timing-raw.json) · [Summary CSV](../../runs/ouro-decode-0c32aac3ef/timing.csv) · [PCA quality](../../runs/ouro-decode-0c32aac3ef/quality-pca.csv) · [Weighted quality](../../runs/ouro-decode-0c32aac3ef/quality-weighted.csv) · [Skeleton quality](../../runs/ouro-decode-0c32aac3ef/quality-skeleton.csv) · [PDF](../../runs/ouro-decode-0c32aac3ef/anchored-comparison.pdf)

## Direct output-weighted control

| Rank | Median decode (ms/token) | Latency vs. dense | Median local relative RMS | Held-out perplexity |
|---:|---:|---:|---:|---:|
| Dense | 120.10 | Reference | 0 | 11.59 |
| 32 | 122.99 | +2.40% | 0.653 | 6,129 |
| 128 | 122.16 | +1.71% | 0.588 | 6,812 |
| 256 | 122.33 | +1.85% | 0.545 | 11,509 |

![Direct weighted projection error and decode trade-off](../../runs/ouro-decode-9f4d22340a/direct-comparison.svg)

*The local error pools 72 layer/pass cells. Next-token KL uses 128 test tokens. Timing uses five 32-token rounds on one T4 in BF16, with the notebook's own dense arm as the reference.*

At every rank, direct weighting reduced local error relative to direct PCA while producing higher held-out perplexity. The anchored weighted fit retained better quality than the direct weighted fit at the same ranks. The anchored fits used residual inputs and near-zero rounding, so this comparison does not isolate the effect of adding the anchor. Timing comparisons use each notebook's dense reference.

[Raw timing](../../runs/ouro-decode-9f4d22340a/timing-raw.json) · [Quality CSV](../../runs/ouro-decode-9f4d22340a/quality-weighted.csv) · [Projection errors](../../runs/ouro-decode-9f4d22340a/projection-weighted.csv)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)

Code that ran is in [code/](code/). The recorded commit is in [SOURCE.md](SOURCE.md).
