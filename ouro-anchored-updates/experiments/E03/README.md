# E03 · Exact correction

**What does the anchor itself cost?**

Linearity gives $Wx_t=Wx_1+W(x_t-x_1)$. The correction has the original width. This isolates the cost of storing, subtracting and adding before any rank reduction.

![First pass x₁ → Store x₁ and Wx₁ → Reuse Wx₁. Later input x(t) → W(x(t) − x₁) → Add to Wx₁.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Save the input and both preactivations per layer for this decode call. Apply the original matrices to the difference. Add before the nonlinear gate. Discard the anchor after the final selected pass.

## How to interpret the result

Check FP32 recovery, then measure rounding in deployment precision. Compare paired token times with dense computation. A slowdown quantifies overhead that a compressed correction must recover.

## Evidence
Pending Kaggle measurements. Planned figure — Projection error distribution and paired latency differences.

[Study index](../../README.md) · [Shared protocol](../../protocol.md)

This chapter was skipped before a branch existed. [SOURCE.md](SOURCE.md)
