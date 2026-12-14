# Ouro speed and quality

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

[Absolute latency, tokens/s and 95% bootstrap intervals](timing.csv) · [Quality scores](quality.csv) · [Raw step times](timing-raw.jsonl)

![Paired latency changes and 95% intervals](latency.png)
