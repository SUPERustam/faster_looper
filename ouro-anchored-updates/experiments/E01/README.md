# E01 · Activation evolution

**Does one token move far between passes?**

Two vectors can point in nearly the same direction while having quite different lengths. The correction must account for both effects.

![Same token & layer → x₁  x₂  x₃  x₄ → Aligned states. Keep x₁ fixed → x(t) − x₁ → Length & angle.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Capture post-attention normalized FFN inputs at each physical layer. For every token, compute $\|x_t-x_1\|/\|x_1\|$ and cosine similarity. Aggregate by layer and pass before pooling.

## How to interpret the result

Read each heatmap column as one pass. A dark band across a layer suggests a repeatable change. Inspect the distribution across prompts to see whether a few outliers created it. Small magnitude alone says little about rank.

## Evidence
Pending Kaggle measurements. The first run will report relative change and cosine similarity as layer-by-pass heatmaps, backed by per-article summaries. It samples 32 training, 16 validation and 16 test articles. Each article contributes 64 teacher-forced decode steps.

[Study index](../../README.md) · [Shared protocol](../../protocol.md)

Code that ran is in [code/](code/). The recorded commit is in [SOURCE.md](SOURCE.md).
