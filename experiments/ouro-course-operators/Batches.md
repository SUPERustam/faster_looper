# Decisions by experiment batch

## Reference and first four screens

**Which numerical idea earned a speedup over its control?** None measured yet. The [previous-score projection](evidence/ef53c741-8dad-4ab4-9780-6b0c2da3525c/result.json) eliminated 3.605% of contiguous 64-row groups at intermediate depths, against 0.542% with no projection and zero for static PCA. The idealized coefficient and score reads cost 6.657% of one dense head. A free exact threshold still leaves a loss of 3.052 percentage points.

**Which implementation beat the incumbent?** None in this batch. The [reference run](evidence/61ebaa62-ea2d-4433-b423-1648ba497656/result.json) found complete agreement on 1,280 validation predictions, including the final logits and live cache across 28 requests. It measured no candidate speedup. The [leverage list](evidence/670d9775-96c9-4233-b41b-53dbf3798f25/result.json) added 98 simulated sweeps at half vocabulary. Raw mass added 83, a contiguous half 22, and corpus frequency 10.

**What did we learn and what comes next?** The score bound discarded 20.95% of individual rows, but groups combine hard and easy rows. The third depth alone at long context reached 9.98% group coverage before accounting for other positions in the same multiplication. Measure grouping and eligibility on real waves. Evaluate frequency as a separate live control, then try correcting early rankings through an offline matrix update. The [MLP rank-128 update](evidence/a5a0068f-3c85-434d-bc88-c084ce2c4384/result.json) exceeded the BF16 budget by at least 30.36× even with hindsight. The [KV stream](evidence/ccf5d10d-49af-4977-8e6b-d09d6ef750f4/result.json) retained one of 3,456 rounded attention vectors exactly. Drop both fixed-subspace state substitutions.

## Live shortlist deployment

**Which numerical idea earned a speedup over its control?** Leverage trailed frequency and the incumbent on all three paired request comparisons. Relative to Fused it lost 2.75%, 1.59% and 2.02% in the fixed workload order. The list excludes too many valuable successors. [Matched data](evidence/f79196e8-f2fd-4ff9-b784-1ac40299c122/result.json)

**Which implementation beat the incumbent?** Ordinary frequency won in the small long-context validation sample, with 0.274% request and 0.426% decode savings. Eight long prompt groups, 95% request interval 0.097–0.509%. The other two request intervals spanned zero. Zero changed IDs and no fallback across 56 interleaved timing blocks. The score and KV audit on two groups per workload found zero differences. No new test-set results or NLA wins yet.

**What comes next?** Improve early ordering without deleting rare tokens, and check if the score bound can omit shared weight blocks in actual waves. Retain frequency as a control with a separate claim.

## Eligibility and correction screens

**Which numerical idea earned a speedup over its control?** No new time measurements in this batch. The [grouped certificate](evidence/e02563d1-de30-42d2-a306-c10489bc063f/result.json) covered no full interior non-emitting wave at batch one. All 120 reachable interior scheduling states require a first-pass readout. At batch four the best shared skip rate was 0.499%, far below the required metadata and projection traffic. Close this exact screening path.

**Which implementation beat the incumbent?** None established. The [third-pass-only ordinary reduced-rank map](evidence/78fc7fd1-a229-4404-864a-8d8d9b261478/result.json) removed nine simulated sweeps, including five in four batch-four requests. The shared rival-weighted map added at least 36. The [prefix kernel solve](evidence/f64c90d0-f8b7-46e8-bcdc-ad03f841991e/result.json) removed six sweeps in exact form, ten with four Nyström-preconditioned iterations and eight with recycled directions. Recycling improved the median 4-step relative residual from 0.18–0.20 to 0.023–0.030, yet saved fewer sweeps than the unrecycled preconditioner. The [orthogonal update](evidence/5f12043d-8844-4f95-b26d-3dc9ea9f8ae6/result.json) matched rebuilding to 6.25×10⁻¹⁶ relative error but added 24 simulated sweeps overall.

**What comes next?** A small sample of batch-four requests accounts for much of the apparent gain. Collect 54 additional validation requests on disjoint articles. Check whether the ranking changes survive on fresh trajectories before spending on isolated timings. Corrections can use a separate precontracted third-pass head at batch four. Batch one needs an explicit extra transform on rows that share a full weight read.

## Independent panel and third-pass deployment

**Which numerical idea earned a speedup over its control?** On [32 fresh batch-four groups](evidence/16470bcd-dd73-4904-abcc-87b4d3739486/result.json), truncating an ordinary half-step residual correction to rank 128 saved 0.457% per request (95% interval 0.128–0.812%) and 0.479% per decode step (0.020–0.955%) against the same full untruncated update. Both used the same number of matrix products and the same extra head storage. Only the predictions changed. This exploratory comparison has not been adjusted for multiple testing.

**Which implementation beat the incumbent?** No reliable change. Paired batch-four request savings versus Fused were 0.164% (−0.086 to 0.660%), with step savings 0.322% (−0.442 to 0.624%). Neither singleton workload separated from zero. The [extra validation reference](evidence/d00227f7-4eaf-459a-b9f9-16c6ce2d4613/result.json) covered 4,800 positions. The 216 four-arm blocks had no differing tokens or fallbacks, and the six sampled final-score and KV replays agreed.

**What comes next?** A smaller subspace can improve decisions relative to a full correction, but a full alternate head still reads the same bytes. Compare lower-traffic integer drafts at matched cost, test reversible power-of-two scaling and examine whether narrower output intervals can avoid full reads. Recheck the other draft predictors on the fresh panel.

## Cheaper weight products and a second check of the predictors

**Which numerical idea earned a speedup over its control?** [INT8 draft projections](evidence/ff9b463f-d17c-4857-8194-77df7f2b38b4/result.json) cost about 50 µs against 82 µs for BF16, a component result. In simulation the ordinary, LDL and margin-weighted roundings added five, four and one sweep respectively. [Dyadic column scaling](evidence/2410d15c-4ceb-4b23-ad67-7c50ddef32b5/result.json) changed lossless storage from 11.620 to 11.607 bits per BF16 weight, only a 0.106% improvement on global scaling. No measured latency gain from scaling yet.

**Which implementation beat the incumbent?** This batch only screened components. A [verifier residual SVD](evidence/b58c016a-1b90-4ad8-a291-f7bc228e9e62/result.json) gave 40.70% ideal net head traffic saving with 16 free refinements, versus 41.42% without the decomposition and 42.30% with blocks. With no refinement the estimated net saving was negative. The arithmetic bound depends on an explicit accumulator model. Do not treat it as a BF16 proof.

**What comes next?** The [new validation trajectories](evidence/826ac669-dda0-4955-b01a-96b7b6d144f5/result.json) reversed the batch-four QR effect. Close that predictor. Direct prefix regression avoided eight simulated sweeps overall and preconditioning avoided six. Price both live. The nearest-neighbor fields in the combined report collide. Use the separate nested kernel and QR results, which show 59 and 91 additional sweeps respectively. Check the decode cost of packed weights and the cost of conservative refinement.

## Live integer drafts

**Which numerical idea earned a speedup over its control?** Neither feedback factorization repeatedly beat ordinary row rounding. At batch four, margin weighting was 0.155% slower in paired requests (95% interval 0.041–0.491% slower). The estimates use the same kernel and row scales.

**Which implementation beat the incumbent?** [Plain INT8 speculation](evidence/c19e38cd-8937-469b-b035-61aa43dd9b7e/result.json) saved 0.370% (0.315–0.696%), 0.198% (0.074–0.301%) and 0.762% (0.375–0.908%) per request on validation. Corresponding step gains were 0.854%, 0.429% and 0.607%. Zero ID changes or fallbacks in 216 timing blocks, and no score or KV changes in six sampled replays. The long-context estimate covers only six prompt groups.

**What comes next?** Advance plain rounding as an independent control. Apply the same charging rule to prompt-specific kernel regression and to any proposed low-rank correction of a smaller draft matrix. No held-out conclusion yet.

## Live prefix regression

**Which numerical idea earned a speedup over its control?** No reliable request improvement over voting. Point estimates for the direct solve were +0.75%, +0.41% and +0.13% versus voting, all with intervals spanning zero.

**Which implementation beat the incumbent?** None. The [live direct method](evidence/e4940084-c253-41f1-aa72-a66b64bf6220/result.json) cost 0.584%, 0.458% and 0.724% more per request. Four steps of Nyström PCG cost 1.702%, 1.006% and 2.821% more. No changed ID, changed audit score or live cache, or fallback in 216 blocks. The first inverse in each workload had maximum entrywise residual below 0.000002.

**What comes next?** The small predicted reduction in replays did not reliably cover the additional computation. Leave the kernel solves out. Check packed exact weights, time conservative vocabulary refinement and test whether a small set of activation coordinates can compensate a cheaper speculative head.

## Pricing packed products, corrections and attention tile deletion

**Which numerical idea earned a speedup over its control?** None. With identical selected columns the [QR-based interpolation](evidence/64f4800c-bd38-4e30-bd40-f3ccd98f9a96/result.json) cut extra simulated sweeps from 98 to 77. Plain INT4 added 132. Even with this improvement the corrected component averaged 23.08 µs slower than INT8. [Losslessly coded weights](evidence/e02ce108-7b2c-43e1-882e-b32d815161e1/result.json) round-tripped 276,824,064 words, but the best tested global and column-specific multiplications were 21.2% and 37.1% slower than cuBLAS, even before patching exceptions.

**Which implementation beat the incumbent?** None qualified to run end-to-end. [Refining 16 vocabulary rows](evidence/c0d466a7-c669-414b-bbd3-0913b38457e8/result.json) certified 80.5–95.2% of simultaneous greedy choices on 4,650 output positions, with no incorrect certified winner in this sample. The extraction and repair alone took 165–184 µs versus 81–83 µs for dense. [Transported attention](evidence/4d025145-ce18-4453-ae11-b1655744c396/result.json) certified zero of 221,184 tiles. Free exact attention mass certified 0.163%. Deleting individual tiles one at a time kept the ideal single-rounding output in only 2.279% of cases.

**What comes next?** Keep the inexpensive INT8 draft as an ablation. Investigate how the later, more accurate pass can overrule an early guess selectively, and whether the score geometry can predict which corrections will pay for themselves. A better residual that still increases replay work or cost fails the baseline requirement.

## Untouched baseline and selection cutoff

**Which numerical idea earned a speedup over its control?** In [the native comparison](evidence/4f9016e7-09f7-4d62-ad4f-f3930a3ed746/result.json), the additional effect of triangular feedback versus nearest INT8 was +0.007%, +0.226% and −0.225% on complete requests. All three intervals included zero.

**Which implementation beat the original baseline?** Plain INT8 plus verified decoding saved 91.965%, 74.668% and 84.844% per request versus untouched original Ouro. Fused alone saved 92.044%, 74.648% and 84.740%. A difference between these medians is not the paired effect. Per-step INT8 savings were 92.702%, 85.096% and 87.264%. No disagreements or fallbacks were detected across 216 paired blocks and six separate score and KV audit prompts.

**What comes next?** Close exploratory work. [Freeze](Finalists.md) five methods and their immediate controls, then audit prediction quality and full latency on the held-out split. Compare with the unmodified model as the primary denominator.

## Quality of the five frozen methods

**Which numerical ingredient earned a speedup?** This batch measured correctness and failure recovery. It makes no performance comparison.

**Which implementations preserved the original output?** All five candidates and the six non-native controls had identical measured scores on [1×512](evidence/e3b24143-920b-4eb8-8e43-db6009056203/result.json), [1×8192](evidence/2575075d-800b-4bd9-a0b9-42732f67b0ee/result.json) and [4×512](evidence/fd79602d-4bb4-42d8-ad67-12efa07c57be/result.json). The pooled next-token accuracy was 3,355 / 6,272 or 53.4917% and perplexity was 8.76308. [Every per-position comparison](Quality.csv) matched both the teacher-forced predictions and the feedback-driven greedy continuations, including all logits and live KV. No natural guard fallback was observed.

**What did we learn and what comes next?** All 15 deliberately rejected requests recovered the correct IDs, last score vector and live cache. The [stress test](evidence/52ada91f-f7a4-41c8-b97f-527b6872c281/result.json) also passed the forced-miss and next-request checks. A forced restart is costly, so the natural count and the stress durations stay separate. Keep all five frozen choices without retuning. Run the two isolated timing cohorts and stop.

## Frozen timing A

**Which numerical ingredient earned a speedup over its control?** For [cohort A](evidence/31a9d6a8-8c85-425e-aa6f-cfe0b3665041/result.json) the equal-weight means were −0.053% for LDL versus nearest, +0.163% for rank-128 truncation versus the full map, and −0.071% for gap weighting versus unweighted truncation. All three 95% intervals spanned zero.

**Which implementation beat the original baseline?** All three at every shape. The LDL implementation achieved a mean 82.908% saving. Ordinary INT8 rounding already saved 0.691%, 0.348% and 0.459% versus Fused. No ID mismatch or fallback in 364 paired blocks. Two additional timing audits per shape matched the reference scores and live cache.

**What did we learn and what comes next?** Margin-aware rounding took four more stack sweeps than nearest on each singleton panel. Rank truncation reduced short singleton sweeps by five but added eight on the long panel. A high retained energy did not consistently reduce corrections. Keep the final comparison restricted to the already frozen prefix and vocabulary methods.

## Frozen timing B and stop decision

**Which numerical ingredient earned a speedup over its control?** In [cohort B](evidence/12bd6fbe-fdd3-4ed1-8d9b-2d6e0b35c99c/result.json), prefix ridge saved +0.407%, +0.400% and −0.398% per full request compared with kernel voting. Leverage saved +0.237%, +0.177% and +0.009% compared with selecting by probability mass. Each interval includes zero. The order here is 1×512, 1×8192 and 4×512. The tested estimates leave room for small positive or negative effects.

**Which implementation beat the original baseline?** Both did on all three workloads. Against the initial four-pass model the paired savings were 90.798%, 74.691% and 83.176% for prefix ridge and 90.741%, 74.335% and 82.636% for leverage. Against Fused, their 4×512 requests took 0.742% and 3.529% longer, respectively. All 364 timing blocks matched and used zero fallbacks. Each timed implementation also passed two separate logit and cache checks per shape.

**What did we learn and what comes next?** Prefix ridge required 17 fewer stack sweeps than voting at 1×512 and five fewer at 1×8192. At 4×512 it caused 65 row restorations compared with 52 for voting. Leverage saved 15 and six sweeps relative to mass at the two singleton workloads, but still used 57 and 51 more sweeps than frequency selection. Better predictions on some prompts did not produce a repeatable full-request gain over the matched controls. Stop at the five frozen ideas. Keep the [ranked comparisons](Results.md), [total setup tradeoffs](Costs.md) and [priority assessment](Novelty.md) together. No new choices will be fitted to these test results.
