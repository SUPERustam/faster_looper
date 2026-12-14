# Ouro pass-four decoding results

[Scores for all three methods](rollout.csv) · [Rollout settings](rollout.json) · [Fit settings](fit.json)

## Follow-up benchmark of the rank-512 anchored correction

Both versions of Ouro-1.4B ran all four passes in eager PyTorch BF16 with SDPA on one H100. They used the same checkpoint, tokens and cache settings. The correction replaced the gate and up projections in all 24 layers on pass four. Each layer reused its first-pass projections and applied a rank-512 update for the current token.

On 2,048 held-out WikiText-2 positions, dense logits matched the original checkpoint exactly. Perplexity was **9.618** for dense Ouro and **27.025** with the correction. Lower perplexity is better.

![Change in decode latency compared with dense Ouro](paired-latency.png)

| Batch | Context tokens | Dense (ms/step) | Anchored (ms/step) | Paired latency change (95% interval) |
|---:|---:|---:|---:|---:|
| 1 | 512 | 52.64 | 53.60 | +1.67% [+1.28, +2.09] |
| 1 | 8,192 | 52.78 | 53.49 | +1.50% [+0.93, +1.91] |
| 4 | 512 | 52.97 | 54.05 | +1.99% [+1.86, +2.25] |

Times are median milliseconds per decode step. Each workload used ten paired repeats of 32 steps after warm-up. Each version ran first five times. The percentage is the median change within pairs. Positive values mean the correction took longer. Intervals bootstrap the ten pairs from this session.

[Aggregated timings](timing.csv) · [Raw step times and order](timing-raw.json) · [Quality metrics](parity.json)
