# E02 · Residual spectrum

**Can one small basis explain changes across many prompts?**

A single token supplies only three differences. Fitting that token alone would give an artificially low rank. A reusable basis must explain new tokens.

![Stack inputs X → Second moment → Ordered directions. Stack deltas ΔX → Second moment → Compare held out.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Pool passes 2–4 within each layer. Diagonalize the uncentered FP32 moment $Z^T Z/n$ for direct and residual inputs separately. Order eigenvalues from largest to smallest. Divide each cumulative sum by the total.

## How to interpret the result

Find ranks reaching 90%, 95% and 99% energy. Compare held-out projection error at matched ranks. A fast energy rise can still hide a direction amplified by the weight matrix.

## Evidence
Pending Kaggle measurements. Planned figure — Energy versus rank, per-layer effective rank and held-out error curves.

[Study index](../../README.md) · [Shared protocol](../../protocol.md)

This chapter was skipped before a branch existed. [SOURCE.md](SOURCE.md)
