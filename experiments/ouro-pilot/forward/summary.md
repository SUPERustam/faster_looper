# Ouro pass-four decoding results

## Prediction quality at every tested rank

All methods scored the same 2,048 held-out WikiText-2 predictions. Dense Ouro scored **9.62** perplexity. Reusing the first-pass projections without updating them scored **18.00**. Lower is better.

Direct low rank approximates the gate and up projections from the current input. Anchored correction adds a low-rank update to the exact first-pass projections. Both methods change only pass four in all 24 layers.

| Rank | Direct low rank | Anchored correction |
|---:|---:|---:|
| 32 | 99.68 | 31.76 |
| 64 | 82.92 | 34.50 |
| 128 | 88.90 | 33.30 |
| 256 | 74.67 | 32.17 |
| 512 | 41.11 | 27.02 |
| 1024 | 15.60 | 16.19 |

Rank 1024 was the first tested rank where both low-rank methods achieved lower perplexity than anchor-only reuse.

[Original pilot scores](pilot-test-pass4.csv) · [Rank 512 scores](../forward-r512/rollout.csv) · [Rank 1024 scores](../forward-r1024/rollout.csv)

## Anchored decode latency

Each value is the median paired change against dense Ouro in the same H100 session. Positive values mean slower decoding. The linked reports contain the intervals and raw timings.

| Rank | Batch 1, 512 tokens | Batch 1, 8,192 tokens | Batch 4, 512 tokens |
|---:|---:|---:|---:|
| 32 | +1.93% | +1.24% | +1.82% |
| [512](../forward-r512/summary.md) | +1.67% | +1.50% | +1.99% |
| [1024](../forward-r1024/summary.md) | +1.53% | +1.61% | +1.92% |

## Follow-up benchmark of the rank-32 anchored correction

Both versions of Ouro-1.4B ran all four passes in eager PyTorch BF16 with SDPA on one H100. They used the same checkpoint, tokens and cache settings. The correction replaced the gate and up projections in all 24 layers on pass four. Each layer reused its first-pass projections and applied a rank-32 update for the current token.

On 2,048 held-out WikiText-2 positions, dense logits matched the original checkpoint exactly. Perplexity was **9.618** for dense Ouro and **31.751** with the correction. Lower perplexity is better.

![Change in decode latency compared with dense Ouro](paired-latency.png)

| Batch | Context tokens | Dense (ms/step) | Anchored (ms/step) | Paired latency change (95% interval) |
|---:|---:|---:|---:|---:|
| 1 | 512 | 51.25 | 52.23 | +1.93% [+1.33, +2.09] |
| 1 | 8,192 | 51.60 | 52.18 | +1.24% [+0.60, +1.36] |
| 4 | 512 | 51.08 | 52.05 | +1.82% [+1.63, +1.93] |

Times are median milliseconds per decode step. Each workload used ten paired repeats of 32 steps after warm-up. Each version ran first five times. The percentage is the median change within pairs. Positive values mean the correction took longer. Intervals bootstrap the ten pairs from this session.

[Aggregated timings](timing.csv) · [Raw step times and order](timing-raw.json) · [Quality metrics](parity.json)
