# E10 · Pass-two confirmation

**Does pass-two reuse or a rank-32 correction accelerate four-pass Ouro while preserving next-token quality?**

![Separate timing and quality workloads](method.svg)

Both interventions affect only the feed-forward gate and up projections in pass two. Anchor reuse takes the pass-one projections. Anchored PCA adds a low-rank correction fitted to the residual. Both run the dense first pass, all four recurrent passes, and the same chunked prefill.

## Procedure

Use batch sizes 1 and 4 at 512 cached tokens and batch size 1 at 8,192. Compare dense, reuse, and rank-32 correction in five paired rounds of 32 tokens per workload after two warm-ups. Separately measure next-token quality across 32 WikiText-2 test articles disjoint from the original eight, with 16 predictions per article following a 128-token prefix. All runs in this notebook used one Tesla T4 and BF16.

## Evidence

| Cached context | Batch | Dense ms/step | Reuse ms/step | Rank-32 correction ms/step |
|---:|---:|---:|---:|---:|
| 512 | 1 | 121.23 | 120.15 (−0.89%) | 128.75 (+6.21%) |
| 8,192 | 1 | 316.52 | 311.61 (−1.55%) | 313.28 (−1.03%) |
| 512 | 4 | 355.02 | 328.04 (−7.60%) | 333.75 (−5.99%) |

| Arm | Perplexity | Change vs. dense (95% interval) | Top-1 agreement |
|---|---:|---:|---:|
| Dense | 8.99 | Reference | 100% |
| Reuse | 9.67 | +7.56% (+3.87% to +11.57%) | 86.3% |
| Rank-32 correction | 10.16 | +13.00% (+8.13% to +18.51%) | 83.8% |

![Median decode latency across three workloads and held-out perplexity](../../runs/ouro-decode-f8ee713c46/confirmation.svg)

*Latency is per decode step. At batch four one step emits four token predictions. Quality was measured only at the separate 128-token inference setting. Bars and lines show point estimates from one seed and one GPU session. The quality intervals resample paired articles 10,000 times.*

Batch four gave the largest latency reduction. The 95% paired round-bootstrap interval was 7.48–7.67% faster for reuse and 5.92–6.07% faster for the correction. In that workload, p95 dropped from 358.44 to 330.75 ms/step with reuse and 336.65 ms/step with correction. At short context and batch one, reuse slightly increased p95 from 125.08 to 126.44 ms/step.

Neither method reached the 10% median latency reduction and 1% relative perplexity margin. Rank-32 correction was slower and less accurate than reuse in this study. Quality at 512 or 8,192 cached tokens, free generation, and cross-GPU variation were outside this confirmation.

[Timing CSV](../../runs/ouro-decode-f8ee713c46/timing.csv) · [Raw timing](../../runs/ouro-decode-f8ee713c46/timing-raw.json) · [Paired quality](../../runs/ouro-decode-f8ee713c46/quality-paired.csv) · [Interval script](../../analysis/summarize_confirmation.py) · [Figure PDF](../../runs/ouro-decode-f8ee713c46/confirmation.pdf)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)

Code that ran is in [code/](code/). The recorded commit is in [SOURCE.md](SOURCE.md).
