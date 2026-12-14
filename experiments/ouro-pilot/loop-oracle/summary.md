# Can the first three Ouro passes predict the fourth?

The selected correction scored 10.285 test perplexity. Ordinary three-pass Ouro scored 10.301 and four-pass Ouro scored 9.618. Both three-pass methods saved about a quarter of decode time on the three measured workloads.

Each pass returns a hidden vector for the current token. We tried to reconstruct the fourth vector by starting at pass three and adding a weighted combination of the two previous changes. The oracle sees the true fourth vector and chooses separate coefficients for every token to minimize squared hidden-state error. Its perplexity measures what those fitted vectors predict through Ouro’s language-model head. A fit that optimizes next-token loss could differ.

Each WikiText-2 split contributed 32 articles and 64 teacher-forced predictions per article after 128 tokens of context. We fitted fixed coefficients on calibration articles and selected the fixed variant with the lowest validation perplexity before replaying it on test.

| Test method | Perplexity ↓ | Top-1 accuracy ↑ | Agreement with pass 4 | Fourth-update energy recovered |
|---|---:|---:|---:|---:|
| Original Ouro, 4 passes | 9.618 | 52.05% | 100.00% | 100.0% |
| Original Ouro, 3 passes | 10.301 | 50.88% | 91.11% | 0.0% |
| Oracle, last update | 10.081 | 51.03% | 91.26% | 8.5% |
| Oracle, both updates | 10.067 | 51.32% | 91.55% | 11.8% |
| Fixed, last update | 10.285 | 51.03% | 91.16% | 1.6% |
| Fixed, both updates | 10.299 | 50.93% | 91.06% | 2.4% |

The table pools squared errors across test tokens after rounding predictions to BF16. Before rounding, the median token had 8.1% of its update energy in the two-direction span. The two directions were numerically distinct across the test set. 0 of 2,048 pairs had absolute cosine above 0.99. The median condition number was 2.07, and its 95th percentile was 3.39.

The one-direction calibration fit used 0.0787 times the latest update. The two-direction fit used -0.0351 times the earlier update plus 0.0828 times the latest. Validation selected **fixed, last update**. With an actual three-pass KV cache it scored 10.285 perplexity and 51.03% accuracy, reproducing the offline scores.

Across 10,000 paired test-article bootstrap samples, the 95% interval for the perplexity change versus three passes was [-0.043, +0.010] for the selected fixed correction and [-0.388, -0.115] for the two-direction oracle.

## H100 decode latency

Batch is the number of sequences decoded together. Context is the number of tokens in each sequence at prefill. Each configuration used one warm-up and six paired repeats of 32 decode steps. The table shows median milliseconds per step, excluding prefill. The final column uses the median of within-repeat percentage changes.

| Batch | Context | 4 passes | 3 passes | 3 passes + fixed correction | Change vs. 4 passes (95% interval) |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 50.76 ms | 38.22 ms | 37.98 ms | -24.97% [-25.30%, -24.68%] |
| 1 | 8,192 | 50.96 ms | 38.52 ms | 38.21 ms | -25.07% [-25.26%, -24.82%] |
| 4 | 512 | 51.24 ms | 38.51 ms | 38.49 ms | -24.92% [-25.06%, -24.73%] |

![Test perplexity and distribution of fourth-update energy explained](oracle.png)

[Split scores](scores.csv) · [Per-article sums](articles.csv) · [Per-token geometry](geometry.csv) · [Calibration coefficients](settings.json) · [Three-pass replay](three-pass-replay.json) · [Timing summary](timing.csv) · [Raw step times](timing-raw.json)
