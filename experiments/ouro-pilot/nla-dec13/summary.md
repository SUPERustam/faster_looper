# December 13 method results

This experiment fits a separate orthogonal input basis for every physical layer and later pass. The cached variant computes the full first-pass gate/up result and subtracts its low-rank approximation on that pass. Later it adds that cached offset to the approximation of the current input. Timing includes building, reading and adding the offset. The earlier sweep used an unrestricted two-factor fit pooled across passes. This run uses per-pass orthogonal input projectors and a smaller calibration sample. The explicit-delta control in this run isolates the effect of caching with identical fitted factors.

## Decode speed and quality

The fixed-rank rows use pass four unless the table specifies a pass schedule. The output-aware basis uses four power iterations.

WikiText-2 uses 2,048 next-token targets. LAMBADA uses exact last-word prediction on a fixed random sample of 64 English test examples. Each latency change compares the variant with its own engine’s four-pass dense baseline, using six paired repeats of 16 decode steps per workload. Negative means faster. Peak is the largest allocated CUDA memory among the three workloads, including the model, active factors, prefill and cache.

### BF16

| Method | Perplexity | Next-token accuracy | LAMBADA correct / 64 | B1 / 512 | B1 / 8,192 | B4 / 512 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (4 passes) | 9.62 | 52.05% | 46 | +0.00% | +0.00% | +0.00% | 9.18 |
| Dense, 2 passes | 15.84 | 48.54% | 34 | -49.47% | -49.52% | -49.57% | 6.12 |
| Dense, 3 passes | 10.30 | 50.88% | 42 | -24.78% | -24.60% | -24.98% | 7.65 |
| Anchor-only, pass 4 | 18.00 | 43.51% | 22 | -0.71% | -0.89% | -1.09% | 9.22 |
| Direct, rank 32 | 41.23 | 34.23% | 25 | +0.88% | +0.90% | +0.56% | 9.23 |
| Cached offset, rank 32 | 28.29 | 38.04% | 17 | +3.73% | +3.56% | +3.95% | 9.23 |
| Direct, rank 64 | 44.41 | 32.62% | 25 | +0.90% | +0.83% | +0.55% | 9.25 |
| Cached offset, rank 64 | 30.07 | 37.30% | 19 | +3.40% | +3.43% | +3.39% | 9.26 |
| Direct, rank 128 | 45.12 | 34.81% | 22 | +0.93% | +0.74% | +0.79% | 9.29 |
| Cached offset, rank 128 | 31.87 | 36.43% | 19 | +3.44% | +3.65% | +3.75% | 9.29 |
| Direct, rank 256 | 48.13 | 33.79% | 24 | +0.65% | +0.51% | +0.30% | 9.38 |
| Cached offset, rank 256 | 35.05 | 35.11% | 21 | +3.38% | +3.52% | +3.63% | 9.38 |
| Direct, rank 512 | 38.99 | 35.40% | 26 | +0.75% | +0.53% | +0.52% | 9.54 |
| Cached offset, rank 512 | 35.11 | 35.79% | 21 | +3.10% | +3.22% | +3.38% | 9.54 |
| Direct, rank 1024 | 20.69 | 41.99% | 32 | +0.80% | +0.77% | +0.48% | 9.82 |
| Cached offset, rank 1024 | 21.45 | 41.60% | 32 | +3.29% | +3.45% | +3.71% | 9.82 |
| Explicit delta, rank 32 | 28.32 | 38.09% | 17 | +2.56% | +2.11% | +2.24% | 9.23 |
| Input-only fit, cached offset, rank 32 | 30.81 | 38.04% | 24 | +3.70% | +3.61% | +3.98% | 9.23 |
| Explicit delta, rank 1024 | 21.46 | 41.65% | 32 | +2.31% | +2.02% | +1.98% | 9.82 |
| Input-only fit, cached offset, rank 1024 | 19.11 | 42.87% | 39 | +3.50% | +3.27% | +3.57% | 9.82 |
| Cached, passes 2–4, rank 32 | 1755.53 | 7.28% | 0 | +7.88% | +7.59% | +8.20% | 9.27 |
| Cached, passes 2–4, validation-selected ranks | 12.73 | 47.02% | 44 | +2.58% | +2.74% | +2.60% | 9.62 |

![BF16 speed and quality](bf16-speed-quality.png)

Dense baseline latency in the three workloads was 50.10, 50.39, 50.48 ms/step, respectively.

[Quality and logit divergence](bf16-quality.csv) · [Timings, 95% intervals and peak memory](bf16-timing.csv) · [Individual task outcomes](bf16-lambada.csv)

### Packed INT4 weights, BF16 activations

| Method | Perplexity | Next-token accuracy | LAMBADA correct / 64 | B1 / 512 | B1 / 8,192 | B4 / 512 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (4 passes) | 11.18 | 49.41% | 40 | +0.00% | +0.00% | +0.00% | 7.51 |
| Anchor-only, pass 4 | 21.09 | 41.21% | 15 | -0.43% | -1.11% | -0.09% | 7.54 |
| Direct, rank 32 | 49.94 | 33.06% | 19 | +1.37% | +1.04% | +1.38% | 7.56 |
| Cached offset, rank 32 | 36.32 | 34.13% | 12 | +5.72% | +5.41% | +5.03% | 7.56 |
| Direct, rank 1024 | 27.09 | 39.79% | 26 | +1.84% | +1.43% | +1.41% | 8.15 |
| Cached offset, rank 1024 | 29.68 | 37.50% | 26 | +5.63% | +4.72% | +5.02% | 8.15 |

![Packed INT4 weights, BF16 activations speed and quality](int4-speed-quality.png)

Dense baseline latency in the three workloads was 48.03, 48.37, 47.86 ms/step, respectively.

[Quality and logit divergence](int4-quality.csv) · [Timings, 95% intervals and peak memory](int4-timing.csv) · [Individual task outcomes](int4-lambada.csv)

Intermediate BF16 ranks (64, 128, 256, 512) were interleaved with their own original-Ouro baseline in a second session. [Intermediate-rank confidence intervals and baseline times](bf16-extra-timing.csv) · [Intermediate-rank scores](bf16-extra-quality.csv)

**Speed and quality together.** No BF16 variant had lower median latency in any measured workload while meeting both original Ouro’s WikiText-2 perplexity and its next-token accuracy.

Executing three full BF16 passes changed latency by -24.98% to -24.60%, with perplexity 10.30 and 42/64 LAMBADA completions. The four-pass baseline scored 9.62 and 46/64.

With packed INT4 projections, the rank-1024 cached method scored 29.68 perplexity versus 11.18 for the INT4 baseline. Paired latency changed by +4.72% to +5.63% relative to that baseline.

With the same output-aware basis at rank 32, the BF16 cached offset scored 28.29 perplexity and the explicit delta scored 28.32.

With the same output-aware basis at rank 1024, the BF16 cached offset scored 21.45 perplexity and the explicit delta scored 21.46.

The two algebraic forms agreed to a maximum relative difference of 3.67e-07 on FP32 probes. BF16 rounds intermediates at different points in the two decode paths. The per-article files retain the paired quality scores.

INT4 uses PyTorch’s packed CUDA weight-only kernel with groups of 128 and affine scales/offsets. All 168 attention and MLP projections are packed. The embedding and language-model head retain their original precision. The cached method reuses the fitted input bases and precomputes the left factors from reconstructed INT4 weights. [Kernel verification](int4-backend.json)

## Fitting and local projection error

Per site, 2,048 training rows and 512 rows from each held-out split were sampled across articles. The output-aware solver runs randomized block power with QR on the gate/up outputs in isometric QR coordinates, then pulls back the output basis and refines the orthogonal input projector against the measured training output loss. The input-only ablation iterates directly on input changes. The rank-r output SVD gives the unrestricted training optimum; the input projector and held-out predictions have a different constraint. CUR samples physical channels and calibration rows by SVD leverage. Its timing includes the SVD it uses. Fit times exclude shared weight QR, data transfers and output transformation.

Median pass-four anchored test error across 24 layers, normalized by the full dense gate/up output RMS. Fit times are per-site medians.

| Solver | Rank | Relative RMS | Median site p95 | Worst token across sites | RMS bound | Fit ms | Fit peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Output power, 2 iterations | 32 | 0.5320 | 0.7920 | 1.188 | 2.475 | 5.5 | 81.0 |
| Output power, 4 iterations | 32 | 0.5286 | 0.7889 | 1.179 | 2.469 | 7.3 | 81.0 |
| Input power, 4 iterations | 32 | 0.5236 | 0.7756 | 1.201 | 2.334 | 4.0 | 4.9 |
| Full output SVD | 32 | 0.5127 | 0.7632 | 1.177 | — | 236.0 | 80.6 |
| SVD-initialized input projector | 32 | 0.5291 | 0.7858 | 1.181 | 2.468 | 239.5 | 81.0 |
| CUR | 32 | 0.5897 | 0.8794 | 1.322 | — | 237.8 | 80.6 |
| Output power, 2 iterations | 1024 | 0.2832 | 0.4270 | 0.712 | 1.607 | 121.6 | 112.0 |
| Output power, 4 iterations | 1024 | 0.2821 | 0.4230 | 0.713 | 1.605 | 160.0 | 112.0 |
| Input power, 4 iterations | 1024 | 0.3193 | 0.4836 | 0.820 | 1.424 | 82.1 | 41.1 |
| Full output SVD | 1024 | 0.2758 | 0.4206 | 0.712 | — | 236.0 | 80.6 |
| SVD-initialized input projector | 1024 | 0.2815 | 0.4191 | 0.700 | 1.614 | 313.7 | 112.0 |
| CUR | 1024 | 0.4573 | 0.6923 | 1.135 | — | 300.9 | 88.0 |

For the pass-four output deltas, the median fraction of calibration squared singular-value energy in the leading 32 directions was 38.4%. At rank 1024 it was 96.8%.

![Held-out anchored projection error across six ranks](projection-error.png)

## Useful rank and timing ceiling

A site qualifies at the smallest tested rank reaching a common projection error tolerance. The adaptive rollout uses validation at 25% relative RMS at each layer/pass. A site that misses the threshold at every tested rank runs dense. The following counts are for validation and the four-iteration output-aware solver.

| Pass | Both qualify | Only anchored | Only direct | Neither | Anchored lower rank among both |
|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 10 | 3 | 11 | 0 |
| 3 | 0 | 3 | 4 | 17 | 0 |
| 4 | 1 | 2 | 3 | 18 | 0 |

The validation-selected rollout approximated 16 of the 72 layer/pass sites and used the full projections at the other 56.

Across the measured orthogonal-projector sites and splits, the largest per-token ratio of actual output error to the operator-norm bound was 0.373. The bound uses the dense weight spectral norm times the omitted input norm. The next singular value describes optimal training spectral error for an unrestricted approximation. [Ranks at 10%, 25% and 50% RMS tolerance](useful-rank.csv)

CUDA events bracket the 48 eligible gate/up projections on pass four. Their elapsed device-stream time includes dispatch gaps between the event markers and is compared with a separate uninstrumented end-to-end decode measurement. Half of that share is the estimated saving if those kernels run twice as fast, before caching overhead.

| Engine | Batch | Context | Eligible event-span share | Estimated saving at 2× |
|---|---:|---:|---:|---:|
| BF16 | 1 | 512 | 2.34% | 1.17% |
| BF16 | 1 | 8,192 | 2.15% | 1.08% |
| BF16 | 4 | 512 | 2.33% | 1.17% |
| INT4 | 1 | 512 | 2.16% | 1.08% |
| INT4 | 1 | 8,192 | 1.95% | 0.97% |
| INT4 | 4 | 512 | 2.14% | 1.07% |

The largest measured BF16 pass-four event-span share was 2.34%. At twice the projection speed the largest estimated end-to-end saving is 1.17% before offset overhead.

**Kernel decision.** The measured ceiling for a twofold projection speedup falls below the proposal’s 10% end-to-end pilot target on all three workloads. These results do not justify a custom pass-four kernel under that criterion.

## Loop dynamics

With historical KV fixed, eight held-out current-token states were probed in FP32. The power iteration measures local sensitivity. The observed update ratio measures successive changes along the actual four-pass trajectory.

| Pass | Median power norm after 16 iterations | Median Ritz radius | Median observed update ratio |
|---:|---:|---:|---:|
| 2 | 1.596 | 1.718 | 1.842 |
| 3 | 1.103 | 1.113 | 0.485 |
| 4 | 1.051 | 1.064 | 0.508 |

[Per-token loop diagnostics](jacobian.csv) · [BF16 profile](bf16-ceiling.csv) · [INT4 profile](int4-ceiling.csv) · [LAMBADA dataset](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4)
