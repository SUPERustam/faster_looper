# Which numerical ideas helped?

[Overall rankings](README.md) · [Paired comparisons](tables/paired.csv) · [Short screens](SCREENS.md)

## Reuse the weight matrix across positions

Ouro applies the same 24 layers four times. For a weight matrix $W$, one matrix product $W[x_1, x_2, \ldots, x_k]$ can apply it to several right-hand sides. Here the columns belong to **different token positions at different passes**. Each column keeps its own hidden state, position and pass-specific attention cache.

The scheduling constraint comes from causality. If the oldest position is about to execute pass four, its successor may already have the inputs for pass three. A later position may be ready for pass two, and a fourth for pass one. Those four projections can share one dense operation. This is a form of blocking that trades extra arithmetic on uncertain inputs for fewer sequential weight applications. The timings measure the total effect of scheduling, kernels and data layout. They do not measure memory traffic directly.

1. **Propose.** An intermediate output guesses the next input. Active positions have strictly decreasing completed depths. The four possible depths give 15 nonempty combinations.
2. **Verify.** Advance each active position by one pass. Check each newer position against the updated prediction of its predecessor. Keep the prefix through the first position whose prediction changed, invalidate its successors and restart from the revised input.
3. **Commit.** A token leaves the pipeline only when the oldest position completes pass four. The next step uses that greedy output. The code clears stale KV entries before attention consumes them.

At 1×512, Fused processed 4,918 position-pass rows in 1,805 shared sweeps across the 32 separate decode measurements. Serial four-pass evaluation would require 4,096 single-position sweeps. At 1×8192 the corresponding counts were 4,896 rows and 1,805 sweeps. More rows and fewer sweeps can coexist. A sweep through wider matrices costs a different amount of time from a single-row sweep. [Per-block counters](tables/blocks.csv)

At **4×512**, the method instead uses two positions. If pass three revises a guess, the decoder retains the previous first-pass state. For each row, pass four can validate the new guess or recover the earlier one. If any row matches neither, the batch recomputes that stage. Hybrid recovered 51 additional transitions compared with Pooled on 992 opportunities in the split measurements, increasing accepted transitions from 744 to 795. Fused uses that same batch-four implementation.

## What each change bought

Each entry is a within-run median percentage reduction against the named control. All four arms in a block share a prompt and GPU. These comparisons have different denominators, so percentages should not be added.

### Decode time saved

| Candidate | Control | 1×512 | 1×8192 | 4×512 |
|:---|:---|---:|---:|---:|
| Fused | Hybrid | 1.174% | 0.712% | −0.006% |
| Hybrid | Pooled | 19.795% | 11.511% | 2.000% |
| Pooled | Serial | 35.863% | 24.729% | 16.960% |
| Combined | Serial | 35.970% | 24.478% | 16.866% |
| Adaptive | Fixed | 0.714% | 0.789% | 5.168% |
| Fixed | Projected | 35.323% | 18.039% | 18.367% |

### Full request time saved

| Candidate | Control | 1×512 | 1×8192 | 4×512 |
|:---|:---|---:|---:|---:|
| Fused | Hybrid | 0.956% | 0.201% | 0.036% |
| Hybrid | Pooled | 17.893% | 6.029% | 1.526% |
| Pooled | Serial | 33.511% | 13.548% | 14.683% |
| Combined | Serial | 33.616% | 13.496% | 14.723% |
| Adaptive | Fixed | 0.766% | 0.392% | 4.070% |
| Fixed | Projected | 30.261% | 9.182% | 15.045% |

- **Projected** uses the earlier 16-coordinate attention guard. Fixed pairs positions and keeps the original prediction from pass two. Adaptive can revise it at pass three.
- **Serial** is a no-speculation four-pass graph with the corresponding optimized prefill. Combined and Pooled use paired projections, a joint readout and a prefill that writes the required keys and values without computing unused final prefix outputs. Pooled reuses capture streams. Its process retained 32 MiB after teardown compared with 576 MiB for Combined. The two versions were measured separately against Serial.
- **Hybrid** widens the schedule for batch one and restores selected rows for batch four. **Fused** combines state movement, the earliest mismatch decision and emission after the original output projection and argmax. Its split measurements had the same counters as Hybrid.

### How much did the last change help?

| Workload | Decode saved vs Hybrid | Request saved vs Hybrid | Request wins |
|:---|---:|---:|---:|
| 1×512 | 1.174% [0.819, 1.259] | 0.956% [0.879, 1.249] | 96 / 96 |
| 1×8192 | 0.712% [0.669, 0.803] | 0.201% [0.068, 0.279] | 62 / 96 |
| 4×512 | −0.006% [−0.115, 0.168] | 0.036% [−0.092, 0.161] | 50 / 96 |

At 1×8192 the full-request estimate was +0.285% with Fused first and −0.066% with Fused second. Treat this sub-percent gain as order-sensitive. At batch four the unchanged implementation supplies a timing control. Brackets are pointwise 95% prompt-group bootstrap intervals.

## Finite precision and fallback

A mathematical identity alone cannot preserve BF16 predictions. Changing the number of rows can change the reduction order. The selected implementation preserves the logical RMS reduction widths of 512 for batch one and 128 for batch four. At 1×512, attention runs in groups of at most two positions. At long context it keeps separate original-size reductions. A wider joint attention screen failed parity at 1×512.

To reuse fixed-size cache storage, the decoder writes large negative multiples of 16 query coordinates into unused key slots and zeros unused values. It clears up to two stale columns in the four-position schedule. The running guard requires a finite stage minimum above 256 and rejects NaNs. A failed guard triggers native four-pass regeneration from the prefilled cache. This safeguard addresses the unused attention slots. It does not certify every possible kernel dispatch or input.

The [stress audit](tables/stress.csv) includes poisoned cache storage, altered draft paths, deliberate zero-query failures at zero-based steps 15 and 31, and reuse after recovery. The fused guard also passed 160 targeted checks. Rejection incurs real work. The ordinary timing runs observed zero such restarts, so their medians do not estimate the cost of frequent rejection.

## Richardson and Chebyshev

The target here is the **fourth iterate**. With normalized pass-boundary states $h_i$, define $u=h_2-h_1$, $v=h_3-h_2$ and $w=h_4-h_3$. A Richardson-style prediction changes the length of an observed step. For the matched 1×8192 run the early and late readouts used $h_2+0.0625u$ and $h_3-0.03125v$.

For a finite-target Chebyshev predictor, approximate the scalar quadratic on $[m-r,m+r]$ by an affine function with residual $(x-m)^2-r^2/2$. This gives the late prediction $h_3+2mv+(r^2/2-m^2)u$. The measured long-context version used $h_2+0.080078125u$ and $h_3+0.03125u$. Both methods affect speculative inputs only. The original fourth-pass output remains authoritative.

A diagnostic tests one assumption behind a simple spectral argument. If a single self-adjoint linear map $A$ satisfied $v=Au$ and $w=Av$, then $u^T w=v^T v$. The observed medians of $u^T w/(v^T v)$ were **−0.054, −0.035 and −0.052** in workload order, far from +1. Each workload used 992 calibration transitions. This rules out that simple model for these histories. More general nonlinear or nonnormal dynamics remain possible. [Selection and diagnostics](tables/polynomial-screen.csv)

### Matched 1×8192 comparisons

| Draft change | Extra sweeps | Decode saved vs Pooled | Request saved vs Pooled |
|:---|---:|---:|---:|
| Chebyshev | 259 → 256 | −0.112% [−0.254, 0.121] | −0.053% [−0.246, 0.086] |
| Richardson | 259 → 267 | −0.126% [−0.241, −0.010] | −0.104% [−0.304, 0.072] |

The paired schedule pays one extra sweep for a successful revised guess and two for a failed final guess. Counts above cover 992 transitions on the split panel. Chebyshev saved three sweeps but showed no reliable wall-clock benefit. Both methods inherited about 21% request savings versus reusable from their underlying two-position decoder. The direct Pooled control isolates the contribution of the drafts. Neither method enters the three-workload ranking.

## Relationship to earlier work

[LoopSpec](https://arxiv.org/abs/2609.17184) and [Wavefront Decoding](https://www.alphaxiv.org/pdf/2609.23033) already overlap drafting and verification across recurrent depth. [LoopSkim](https://arxiv.org/abs/2611.19896) studies verification at multiple depths, and [PackLoop](https://www.alphaxiv.org/pdf/2611.30205) investigates row packing under concurrency. These precedents preclude claiming the general idea of multi-position speculative execution as new. The evidence here concerns this combination of depth scheduling, bounded cache repair, row restoration and finite-precision checks against the reusable Ouro baseline.

[Richardson acceleration](https://arxiv.org/abs/2412.08076) and [multisecant methods](https://onlinelibrary.wiley.com/doi/10.1002/nla.617) provide context for the exploratory predictors. Their convergence assumptions are separate from the empirical four-pass latency question.

## Measurement details

- Model revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` and WikiText-2 revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Measurements used PyTorch 2.10.0+cu128, Transformers 4.57.1 and Triton 3.6.0 on H100.
- `split` is synchronized request time minus timed prefill, divided by 32. `request` is uninterrupted wall time for the full call. Inputs start resident on the GPU. Each call ends with generated IDs on the host. A separate 33rd prompt group exercises setup.
- In [blocks](tables/blocks.csv), `test` is the candidate and `control` names the additional same-run comparator alongside native and reusable. `active_cards` records host activity at a block boundary. A blank counter was unreported or did not apply. Group IDs are zero-based within workload. Hashes identify the inputs and generated outputs without distributing the text.
- The [latency table](tables/latency.csv) records a shared process with several implementations resident. Its adjusted memory subtracts other arms’ private residency. For deployment cost use [standalone builds](tables/startup-memory.csv), with separate allocated and reserved peaks. Model loading is excluded.
- The [index](tables/run-index.csv) identifies original measurement runs and short source revisions. It covers the follow-up from the first balanced short-context timing attempt through the last Fused stress test. The standalone CSVs and verifier reproduce the tabulation without requiring those experimental branches.
