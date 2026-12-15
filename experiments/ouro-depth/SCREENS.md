# Exploratory results, best to worst

[Six fully evaluated versions](README.md) · [Screen data](tables/screens.csv) · [Run index](tables/run-index.csv)

## Short wall-clock screens

The 40 entries below completed all three shapes, passed the screen’s parity checks and included reusable as a reference. The three workload columns give paired **decode** savings against reusable. The last two columns average each endpoint across the three workloads, with equal weights. The ranking uses unrounded decode savings.

Most screens used 16 full requests and eight separate decode measurements per shape. The attention tile screen used 24 and 12. Methods often share an optimized parent. A large number in this table can reflect inherited improvements. [Direct same-run comparisons](METHODS.md#what-each-change-bought) estimate the incremental benefit for the finalists. Prompts, sample sizes and host load differ between screens and full evaluations.

| Rank | Approach | 1×512 | 1×8192 | 4×512 | Mean decode | Mean request |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | Hybrid with fused routing | 47.03% | 30.08% | 28.49% | 35.20% | 34.16% |
| 2 | Hybrid with selective row restore | 46.04% | 29.93% | 28.95% | 34.97% | 34.21% |
| 3 | Four positions, attention in pairs | 46.17% | 29.19% | 25.79% | 33.72% | 32.77% |
| 4 | Four positions, separate attention | 45.50% | 29.20% | 24.90% | 33.20% | 32.94% |
| 5 | Three positions, attention in pairs | 44.76% | 29.11% | 24.99% | 32.95% | 32.25% |
| 6 | Joint decode with original prefill | 36.17% | 24.54% | 27.78% | 29.50% | 22.33% |
| 7 | Restore selected rows with shared streams | 36.32% | 23.82% | 28.32% | 29.49% | 29.50% |
| 8 | Fuse the numerical guard | 36.26% | 24.42% | 27.69% | 29.45% | 29.51% |
| 9 | Ordered residual reductions in prefill | 36.36% | 24.12% | 27.86% | 29.45% | 29.14% |
| 10 | Attention on emitted prefix banks | 36.27% | 24.13% | 27.53% | 29.31% | 29.13% |
| 11 | Joint readout and causal prefix | 36.01% | 24.14% | 27.67% | 29.27% | 29.29% |
| 12 | One Richardson step on Gram history | 37.66% | 23.44% | 26.68% | 29.26% | 29.43% |
| 13 | Pack only prefix QKV projections | 36.08% | 23.88% | 27.18% | 29.05% | 29.32% |
| 14 | Richardson draft | 36.47% | 23.34% | 26.99% | 28.93% | 29.14% |
| 15 | Finite-target Chebyshev draft | 36.34% | 23.67% | 26.75% | 28.92% | 29.23% |
| 16 | Four Richardson steps on Gram history | 37.89% | 23.04% | 25.56% | 28.83% | 28.76% |
| 17 | Equilibrium Chebyshev draft | 36.19% | 23.64% | 26.64% | 28.83% | 29.07% |
| 18 | Fourth-degree Chebyshev on Gram history | 36.99% | 23.72% | 24.16% | 28.29% | 28.39% |
| 19 | Revised pair with shared readout | 36.33% | 19.07% | 25.17% | 26.86% | 20.57% |
| 20 | Block maxima in the third-pass revision | 35.87% | 19.13% | 25.23% | 26.74% | 20.60% |
| 21 | Restore rows from two guesses | 35.73% | 18.69% | 25.64% | 26.69% | 20.75% |
| 22 | Capture existing prefill | 35.72% | 18.94% | 24.61% | 26.42% | 23.08% |
| 23 | Causal prefill with fused RoPE and cache writes | 35.57% | 18.31% | 24.78% | 26.22% | 27.18% |
| 24 | Consecutive pass layout 3, 1, 4, 2 | 35.39% | 18.68% | 24.24% | 26.11% | 20.23% |
| 25 | Conditional replay | 35.26% | 18.76% | 23.98% | 26.00% | 20.05% |
| 26 | Packed prefix with direct KV writes | 35.78% | 18.07% | 23.95% | 25.94% | 26.39% |
| 27 | Third-pass Gram correction | 35.87% | 17.82% | 23.66% | 25.78% | 19.94% |
| 28 | Second-pass extrapolation | 35.44% | 18.62% | 22.78% | 25.62% | 19.90% |
| 29 | Secant margin on competing tokens | 36.48% | 17.55% | 22.70% | 25.58% | 19.77% |
| 30 | Gram corrections at both depths | 36.37% | 16.73% | 22.25% | 25.11% | 19.63% |
| 31 | Fixed pair with shared readout | 34.81% | 16.81% | 22.30% | 24.64% | 19.11% |
| 32 | Fixed pair with Gram correction | 35.99% | 16.53% | 19.62% | 24.05% | 18.78% |
| 33 | Speculative alternatives with copied cache border | 37.22% | 8.48% | 21.67% | 22.46% | 17.94% |
| 34 | Staggered pass pairs with separate attention | 34.41% | 16.73% | 14.62% | 21.92% | 16.85% |
| 35 | Passes one and four with separate attention | 20.99% | 11.86% | 12.87% | 15.24% | 11.76% |
| 36 | Attention tile geometry controls | 2.65% | 1.60% | 2.99% | 2.41% | 1.91% |
| 37 | Smaller attention slab | 2.28% | 1.69% | 2.86% | 2.28% | 1.87% |
| 38 | BF16 activation displacement table | 1.79% | 0.95% | 0.67% | 1.14% | 0.90% |
| 39 | Rotary diagonal table | 1.12% | 1.05% | 1.02% | 1.07% | 0.83% |
| 40 | Signed support by phase pair | 1.55% | 0.85% | 0.23% | 0.88% | 0.66% |

## Why six screens have no rank

An absent workload received no imputed score. A parity failure excludes that implementation even where it ran quickly on another shape. The [screen CSV](tables/screens.csv) preserves results from eligible individual shapes.

| Approach | Reason |
|:---|:---|
| Cache-bank adjacency control | No reusable reference |
| Delay the first correction | 1×512 parity failure |
| Interleaved passes one and four | 1×8192 parity failure, 4×512 parity failure |
| Packed pairing at batch four | 1×512 absent, 1×8192 absent |
| Parallel attention at original shapes | 1×512 absent |
| Unrestricted joint attention | 1×512 parity failure |

## Results with different evidence

- **Earlier projection control.** The balanced warm-request checks showed 1.573% saved at 1×512 and 0.994% at 4×512 versus reusable. Those runs predated the common three-shape schedule.
- **Fresh long prompts.** Combined saved 24.52% per decode step and 20.61% per full request against reusable at 1×8192 on a separate panel. Too few new prompt groups were available to complete a matching fresh panel for both shorter workloads. The primary ranking uses the original comparison prompts on all three.
- **Polynomial drafts.** On the original 1×8192 prompts, Richardson and finite Chebyshev both trailed the otherwise matching Pooled decoder by less than 0.2% on either endpoint. [Equations, controls and intervals](METHODS.md#richardson-and-chebyshev)
- **Weight reuse.** The best two-right-hand-side kernels yielded a 1.82× component ratio across four families. A 576 MiB table for the first query, key and value projections did not save time at batch one. Keeping one down projection in L2 increased latency by 1.60%. Directly sharing dense multiplies across positions gave the strongest end-to-end results.
- **Future-token oracle.** Supplying correct proposals saved 25.02% and 10.26% of batch-one request time at short and long context. Live suffix guesses were accepted less than 24% of the time and increased request latency by 10.45% and 16.11%. The oracle omitted the work of obtaining and correcting a guess.
- **Numerical failures.** Split-K attention changed scores, cache values and tokens. The first lossless KV dot-product probe failed equality. A corrected component check covered 35,651,584 words, without demonstrating a full-decoder gain.

## Predictions of correction cost

These are **counts**, with no millisecond conversion. After rule selection on one half of the trajectories, the second half provided 16 check groups for batch one and four groups for batch four. A positive entry means fewer extra sweeps than unmodified guesses on the same schedule. Negative entries mean more work. The four-position model includes possible schedules beyond those used in the final implementation.

| Schedule | Workload | Extra sweeps before | Changes in sweeps saved, best first |
|:---|:---|---:|:---|
| Four positions | 1×512 | 289 | Affine multisecant +5, Gram corrections +3, Spectral deflation −4, Triangular increments −4, Finite Chebyshev −6, Richardson −6, Secant and Aitken −6, Equilibrium Chebyshev −8 |
| Four positions | 1×8192 | 372 | Gram corrections +13, Richardson +9, Spectral deflation +7, Affine multisecant +2, Equilibrium Chebyshev −2, Finite Chebyshev −2, Secant and Aitken −2, Triangular increments −4 |
| Four positions | 4×512 | 191 | Equilibrium Chebyshev 0, Richardson 0, Finite Chebyshev −1, Gram corrections −10 |
| Two positions | 1×512 | 100 | Gram corrections +1, Finite Chebyshev −2, Richardson −3, Equilibrium Chebyshev −4 |
| Two positions | 1×8192 | 158 | Gram corrections +12, Richardson +8, Finite Chebyshev +3, Equilibrium Chebyshev −3 |
| Two positions | 4×512 | 86 | Equilibrium Chebyshev 0, Richardson 0, Finite Chebyshev −1, Gram corrections −9 |
| Row restoration | 4×512 | 80 | Triangular increments +4, Secant and Aitken 0, Affine multisecant −1, Spectral deflation −7 |

A Gram correction removed 13 extra sweeps in the long-context four-position model and added 10 on the four-row short-context model. The correction itself has a computation cost. The selected rules and raw counts are in [draft checks](tables/draft-checks.csv), with the [polynomial search details](tables/polynomial-screen.csv) available separately.

## Accounting for all attempts

The [run index](tables/run-index.csv) records 18 matched timing runs, six quality audits, three single-workload comparisons, 46 shorter screens, two earlier timings, nine setup studies, four stress tests, eight count models, 15 diagnostics and ten incomplete attempts. Each attempt has one row. The rank columns refer to separate tables. Incomplete runs record the reason and contribute no latency estimate.
