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

## Tesla T4 screen

The anchored comparison shared with E06 is reported in [that chapter](../E06/README.md). This chapter adds the separate direct output-weighted control.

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

## Evidence from two H100s on JH

Output weighting reached 46.20% pooled validation projection error at rank 64, close to the 46.36% of direct compression at rank 128. This is a local rank advantage at one error level. In the full validation rollout, even rank 1,024 gave perplexity of 680.68 with output weighting and 2,628.70 with skeleton selection. The dense reference was 8.60.

The local percentages use the square root of total squared error divided by total dense output energy, pooled over 24 layers and passes 2–4.

[Local projection errors](../../runs/e05-e10-d60g2mcf/validation-local.csv) · [Validation quality](../../runs/e05-e10-d60g2mcf/validation-quality.csv) · [Validation timing](../../runs/e05-e10-d60g2mcf/validation-timing.csv) · [Held-out comparison](../E10/README.md)

[T4 code](code/) · [T4 commit](SOURCE.md) · [Shared H100 commit and run](../../commits.md)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)
