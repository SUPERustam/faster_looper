# E09 · Layer allocation

**Where is another rank increment most useful?**

One width can overspend on insensitive layers. Approximation errors measured in isolation provide a first estimate of where additional directions help.

![Validation error → Gain per cost → Allocate ranks. Uniform ranks → Same budget → Compare rollout.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Starting at rank zero, assign the next available increment with the largest reduction in validation relative squared projection error per added multiply. Stop at the uniform allocation budget. Break ties by layer index.

## How to interpret the result

Compare actual time and quality against the uniform reference. Many small matrix shapes can change latency even with equal arithmetic counts.

## Evidence

At a total rank of 768, the allocator chose rank 32 in all 24 layers. The two PCA arms therefore ran the same computation and reported identical held-out perplexity (31.42). The dense reference scored 11.59. The difference between 130.14 and 129.81 ms/token reflects timing variation between two copies of the same method. Both were slower than the 121.81 ms/token dense reference.

![Selected rank across layers versus uniform rank 32](../../runs/ouro-decode-0627a8246b/layer-ranks.svg)

*The solid bars show selected ranks and the dashed line shows uniform rank. Rank 256 in the timing CSV denotes the factor cap. The per-layer allocation CSV records the executed ranks.*

Re-running the allocator on the saved validation errors at mean rank 64 yielded ranks of 32, 64, 96 and 128. The mean validation relative squared projection error was 0.2928 for the selected allocation, compared with 0.2956 for uniform rank 64. The follow-up below measures both rank-64 budgets on the separate test split and pairs them with dense timing.

[Executed ranks](../../runs/ouro-decode-0627a8246b/layer-ranks.csv) · [Validation errors](../../runs/ouro-decode-0627a8246b/projection-pca.csv) · [Timing data](../../runs/ouro-decode-0627a8246b/timing.csv) · [Quality data](../../runs/ouro-decode-0627a8246b/quality-selected.csv)

## E09b · Mean rank 64

| Variant | Median decode (ms/token) | P95 (ms/token) | Held-out perplexity |
|---|---:|---:|---:|
| Dense | 126.14 | 131.11 | 11.59 |
| Uniform rank 64 | 134.11 | 143.04 | 31.77 |
| Selected allocation | 133.87 | 138.54 | 32.76 |

![Ranks allocated across the 24 physical layers](../../runs/ouro-decode-00f1b51e68/layer-ranks.svg)

*All variants ran four passes on one Tesla T4 in BF16. The two allocation arms modified pass four. The mean rank was 64 in both arms. Timing used five 32-token rounds at batch one with 512 cached tokens. Quality used 128 test tokens across eight articles.*

The selected allocation gave ranks 96–128 to layers 4–11 and rank 32 to 11 of the later layers. Compared with uniform, the selected median latency changed by −0.18% (95% paired round-bootstrap interval −0.71% to +0.21%). Perplexity rose by 3.1%. Reducing the local validation projection objective did not improve held-out decoding quality at this budget.

[Allocation PDF](../../runs/ouro-decode-00f1b51e68/layer-ranks.pdf) · [Allocation CSV](../../runs/ouro-decode-00f1b51e68/layer-ranks.csv) · [Timing CSV](../../runs/ouro-decode-00f1b51e68/timing.csv) · [Raw timing](../../runs/ouro-decode-00f1b51e68/timing-raw.json) · [Uniform quality](../../runs/ouro-decode-00f1b51e68/quality-uniform.csv) · [Selected quality](../../runs/ouro-decode-00f1b51e68/quality-selected.csv)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)

Code for the rank-32 allocation is in [code/](code/) ([SOURCE.md](SOURCE.md)). Code for mean rank 64 is in [E09b](../E09b/README.md).
