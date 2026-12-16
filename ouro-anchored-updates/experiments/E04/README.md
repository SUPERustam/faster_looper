# E04 · Anchor only

**How much does the later change matter?**

Setting the correction rank to zero gives $\hat y_t=Wx_1$. The later input no longer affects these projections. Attention and the residual stream still evolve.

![First pass → Store gate & up → Exact anchor. Later passes → Read stored pair → SwiGLU → down.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Reuse both preactivations for the same layer and batch row. Start with pass four. Compare final logits on identical prefixes while each variant maintains its own KV cache.

## How to interpret the result

Inspect the worst layers and top-1 disagreement. If adding a correction fails to improve on reuse, the factors have yet to justify their cost.

## Evidence
Pending Kaggle measurements. Planned figure — Error heatmap, final-logit KL and latency against dense decoding.

[Study index](../../README.md) · [Shared protocol](../../protocol.md)

This chapter was skipped before a branch existed. [SOURCE.md](SOURCE.md)
