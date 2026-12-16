# E05 · Direct low rank

**What can conventional compression achieve?**

Project the current input into a small subspace and expand it directly into gate and up outputs. The approximation is $WBB^T x_t$.

![Calibration X → Fit basis B → Precompute WB. Current x(t) → Bᵀx(t)  ·  rank r → Apply WB.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Fit an input PCA basis per layer on uncentered calibration activations from passes 2–4. Use the model-weight dtype for the activations, fit tensors, and factors. Apply the correction to the current activation directly, with no delta or near-zero threshold. Keep pass one and prefill dense. Match the anchored comparison's calibration samples, ranks, and pass schedule.

## How to interpret the result

Read the smallest rank that meets an error threshold. This control determines how much improvement could come from ordinary activation compression.

## Tesla T4 screen

The first T4 screen uses model-dtype input PCA at ranks 32, 128 and 256. It modifies passes 2–4 and includes a dense control in every timing round. The shared screen uses 16 calibration, 8 validation and 8 test articles and times 32 decoded steps at batch one after 512 prompt tokens.

All three direct PCA ranks were slower than dense Ouro on this Tesla T4 BF16 run. Lower local projection error at higher rank coincided with worse held-out perplexity when the approximation was applied across all 24 layers in passes 2–4.

| Arm | Median decode (ms/token) | Change vs. dense (95% interval) | Median local relative RMS error | Held-out perplexity | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| Dense | 116.69 | Reference | 0 | 11.59 | 100% |
| PCA rank 32 | 119.10 | +2.07% (1.80–2.39%) | 0.678 | 3,232 | 9.4% |
| PCA rank 128 | 118.66 | +1.69% (1.34–2.06%) | 0.617 | 4,692 | 5.5% |
| PCA rank 256 | 118.60 | +1.64% (1.43–1.91%) | 0.581 | 4,995 | 7.0% |

![Held-out projection error by rank and next-token KL versus decode latency](../../runs/ouro-decode-08e5af800e/direct-comparison.svg)

*Left pools the 72 layer/pass cells evaluated on dense states. Right shows mean next-token KL over 128 held-out tokens, with the dense median latency marked by the dashed line. The table's latency intervals bootstrap five matched timing rounds 10,000 times within one GPU session. The quality estimates use eight articles.*

The layer-local test starts each projection from a dense state. In the full decode, approximations change later inputs and cached values. The two measurements therefore answer different questions. The data do not isolate which layers or passes account for the largest quality loss.

[Figure PDF](../../runs/ouro-decode-08e5af800e/direct-comparison.pdf) · [Timing CSV](../../runs/ouro-decode-08e5af800e/timing.csv) · [Raw timing](../../runs/ouro-decode-08e5af800e/timing-raw.json) · [Held-out quality](../../runs/ouro-decode-08e5af800e/quality-pca.csv) · [Projection errors](../../runs/ouro-decode-08e5af800e/projection-pca.csv)

## Evidence from two H100s on JH

Direct compression across passes 2–4 was inaccurate even at rank 1,024. Its validation perplexity was 983.19 against 8.60 for dense decoding. On the 512-token validation workload the median rose from 48.98 to 50.03 ms/token. The E10 direct control is a separate, narrower intervention on pass 2 only.

[Local projection errors](../../runs/e05-e10-d60g2mcf/validation-local.csv) · [Validation quality](../../runs/e05-e10-d60g2mcf/validation-quality.csv) · [Validation timing](../../runs/e05-e10-d60g2mcf/validation-timing.csv) · [Held-out comparison](../E10/README.md)

[T4 code](code/) · [T4 commit](SOURCE.md) · [Shared H100 commit and run](../../commits.md)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)
