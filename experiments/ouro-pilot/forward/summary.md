# Ouro pass-four decoding results

## Prediction quality of all three methods

The original pilot scored 2,048 held-out WikiText-2 predictions. Each method changed the gate and up projections on pass four. Lower perplexity means better predictions.

| Method | Pass-four computation | Rank | Perplexity |
|---|---|---:|---:|
| Dense Ouro (baseline) | Compute both projections in full | — | 9.62 |
| Anchor-only reuse | Reuse both first-pass projections | — | 18.00 |
| Direct low rank | Approximate both projections from the current input | 32 | 99.68 |
| Anchored low-rank correction | Add a low-rank update to both first-pass projections | 32 | 31.76 |

Anchor-only reuse had the lowest perplexity among the shortcuts across all tested ranks (32, 64, 128 and 256). Dense Ouro had the lowest perplexity overall. [Pilot scores at every rank](pilot-test-pass4.csv)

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
