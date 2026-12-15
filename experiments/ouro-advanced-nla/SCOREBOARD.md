# Ouro advanced NLA

**0.71–1.74% less warm decode time** and **0.63–1.78% less whole-request time** versus the published reusable four-pass decoder. The four programs scored **163,819/301,947 correct**, 54.2542% accuracy, 8.23157 perplexity and 100% agreement with original four-pass Ouro. The campaign did not reach a further 10% reduction over the reusable decoder.

| Isolated panels | Original ms | Reusable ms | Projected ms | Decode saved | Request saved | Decode saved vs original |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 512 | 41.95–43.52 | 6.95–6.98 | 6.83–6.86 | **1.54–1.74%** | 1.21–1.78% | 83.70–84.30% |
| 1 × 8192 | 42.23–43.30 | 9.84–9.87 | 9.74–9.75 | **1.00–1.35%** | 0.63–0.72% | 76.94–77.49% |
| 4 × 512 | 42.39–43.50 | 8.94–8.99 | 8.87–8.88 | **0.71–1.23%** | 0.74–0.85% | 79.02–79.62% |

Values are ranges of panel medians. Warm measurements use 16 paired 32-step trials and 10 separate whole requests per shape. Reported milliseconds are per batched step. The first two savings columns use the reusable baseline.

### Branches

Validation savings are percentages in 1 × 512 / 1 × 8192 / 4 × 512 order. The screen, oracle and component tests have no whole-decoder speed estimate. Attention output errors use median relative L2.

| Method | Work targeted | Decode saved, % | Quality or limiting result |
|---|---|---|---|
| Block Arnoldi + ridge | Fourth pass | Screen | PPL 8.9094 vs 8.4563 |
| SVD / direct RRR | Fourth pass | Screen | PPL 8.8970 / 8.8922 |
| Pivoted QR + ID | Historical KV reads | Screen | 83.5% output error |
| Chebyshev moments | Read each cached key | Screen | Degree 32 needs 4.65e+33 features |
| Sampled QR solve | Most of pass four | Oracle | 128 free values, PPL 8.9170 |
| Ball / box bounds | Low-mass blocks | Screen | No pages skipped |
| Nonnegative least squares | Full KV scan | Screen | 19.5% output error |
| Product-metric SVD | Polynomial state | Screen | Rank 3, 67.4% output error |
| Low-rank logit bound | Vocabulary rows | Screen | 0.0144% of rows excluded |
| Butterfly RMS | Barriers in reductions | Component | Exact, 2.8% slower at batch 1 |
| Separate live stores | Per-row conditional | 0.95 / 0.57 / 0.76 | Exact on validation |
| Current-key bound | First-key fetch | 1.34 / 0.90 / 1.14 | Exact on full stream |
| 16-coordinate projection | Unused key writes | 1.93 / 1.12 / 1.37 | Exact on full stream |
| Reuse prior projection | Repeated tail writes | 1.45 / 0.88 / 0.62 | Exact on validation |
| Single bound | One reduction | 1.86 / 1.14 / 0.89 | Greedy ID checks only |
| 8 coordinates, one warp | Cross-warp work | 1.12 / 1.03 / 1.13 | Greedy ID checks only |
| 128-step projection | Test the entire tile | 1.36 / 1.12 / 1.21 | Greedy ID checks only |

The isolated long-context width comparison saved 0.304 [0.216, 0.374]% and 0.141 [0.054, 0.196]% per step on two H100s. Its incremental benefit for whole requests was inconclusive on the second device. Most of the gain survives at full width.

With a loaded checkpoint and a new process per arm, the median first 1 × 512 request took **1,864 ms original, 1,142 ms reusable and 1,139 ms projected**. Each optimized request paid for packing, the lookup table, graph capture, prefill and generation. There were four cold observations per arm and shape. Treat startup differences as descriptive. [Cold trials](TIMING.md#fresh-process-startup)

[Detailed methods](METHODS.md) · [Individual timings and peak memory](TIMING.md) · [Test scores](test-summary.json) · [Ledger](experiments.csv)
