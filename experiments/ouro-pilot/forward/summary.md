# Ouro pass-four decoding results

See the [fourth-pass extrapolation experiment](../loop-oracle/summary.md) for hidden-state recovery, next-token scores and latency with a three-pass cache.

## December 13 cached-offset run

The new output-aware cached method scored **21.45** perplexity at rank 1024 against **9.62** for dense Ouro. Its paired BF16 latency changes ranged from **+3.29%** to **+3.71%** across the three workloads. [Fitting comparisons, task accuracy, INT4, fewer-pass controls and profiler results](../nla-dec13/summary.md)

## Decode speed and quality at every rank

All variants use the same checkpoint, four passes and BF16 SDPA on one H100. Each low-rank variant uses contiguous factors from the same rank-1024 fit. Quality and latency were remeasured with those exact factors. Perplexity and next-token accuracy use 2,048 held-out WikiText-2 predictions. Lower perplexity and higher accuracy are better.

Original Ouro uses the checkpoint’s native decoder and is the timing baseline. Matched dense uses the experiment’s layer forward with full projections. Its logits matched native Ouro exactly.

The last three columns give paired changes in milliseconds per decode step relative to original Ouro, expressed as percentages. Negative means faster. Each workload used ten repeats of 32 steps after warm-up, with identical teacher-forced tokens in every variant.

| Method | Rank | Perplexity | Accuracy | B1 / 512 | B1 / 8,192 | B4 / 512 |
|---|---:|---:|---:|---:|---:|---:|
| Original Ouro | — | 9.62 | 52.05% | +0.00% | +0.00% | +0.00% |
| Matched dense | — | 9.62 | 52.05% | +0.54% | +0.46% | +0.31% |
| Anchor-only | — | 18.00 | 43.51% | -0.57% | -0.19% | -0.14% |
| Direct | 32 | 99.63 | 29.64% | +1.26% | +1.09% | +0.81% |
| Direct | 64 | 82.99 | 29.74% | +1.13% | +1.02% | +0.90% |
| Direct | 128 | 88.95 | 29.64% | +1.14% | +1.28% | +0.87% |
| Direct | 256 | 74.70 | 30.57% | +1.12% | +1.19% | +0.85% |
| Direct | 512 | 41.15 | 34.38% | +1.13% | +1.12% | +0.88% |
| Direct | 1024 | 15.60 | 44.92% | +1.15% | +1.18% | +0.84% |
| Anchored | 32 | 31.77 | 37.21% | +2.23% | +2.60% | +2.82% |
| Anchored | 64 | 34.47 | 35.74% | +2.26% | +2.67% | +2.90% |
| Anchored | 128 | 33.29 | 36.77% | +2.24% | +2.60% | +2.92% |
| Anchored | 256 | 32.16 | 37.60% | +2.21% | +2.49% | +2.88% |
| Anchored | 512 | 27.02 | 38.57% | +2.20% | +2.59% | +2.78% |
| Anchored | 1024 | 16.19 | 44.92% | +2.15% | +2.66% | +2.84% |

The best shortcut by perplexity was direct at rank 1024 (15.60). Original Ouro scored 9.62. For that shortcut, the 95% paired article-bootstrap interval for perplexity divided by original Ouro perplexity was 1.51–1.75.

[Absolute latency, tokens/s and 95% bootstrap intervals](../speed-quality/timing.csv) · [Quality scores](../speed-quality/quality.csv) · [Raw step times](../speed-quality/timing-raw.jsonl)

![Decode latency for every method and rank](../speed-quality/latency.png)

## Earlier prediction-quality runs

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

## Earlier anchored decode latency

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
