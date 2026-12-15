# Frozen comparison of five numerical ideas

Original unmodified four-pass Ouro is the primary speed and quality baseline. Compare every candidate with the same four-pass verifier, Fused as an optimized control, and one immediate ablation. This decision uses the first 22 completed runs and the native validation run only. The new test data have not been opened at this decision. The public corpus was used by earlier campaigns.

| Idea | Candidate | Immediate control | What the comparison can identify |
|---|---|---|---|
| Margin-weighted LDL feedback | margin | nearest | Does triangular error feedback earn anything beyond ordinary INT8 rounding with identical scales and kernel? |
| Truncated residual prediction | isotropic | full | Does rank-128 SVD truncation improve a full third-to-fourth ridge map? |
| Two-sided gap projection | rivals | isotropic | Does weighting output directions by the competing final-token gaps improve plain rank truncation? |
| Prefix kernel regression | direct | vote | Does solving the shifted squared-cosine system beat normalized kernel voting? |
| Spectral vocabulary selection | leverage | mass | Does singular-subspace leverage retain more useful rows than unprojected probability mass? Use frequency as another simple control. |

Freeze the decisions above, B10 half step and ridge, B11 layout and saved packed heads, B5 lists, B16 landmarks and predictor formula. Exact artifact hashes and method names are in [Frozen.json](Frozen.json). The projection variants share a fit but solve different approximation objectives. The two-sided method changes the right metric through a second Cholesky factor. No retuning from observed test performance. Validation-only failures are included as comparators in this fixed five-way comparison at the owner's request.

## Evaluation

* On the pinned WikiText-2 test stream use 35 short, 21 long and 35 four-row groups in that order. Draw contiguous non-overlapping windows after a deterministic article shuffle. Each has $c$ prefill tokens, one seed, and 32 next-token targets. That gives 6,272 distinct teacher targets across 196 rows. Greedy generation is a separate 6,272 choices, with no counting of duplicates across implementations and replays.
* Audit every generated and teacher-forced position against the original. Check float word differences, scores, top-1, perplexity and next-token accuracy, and all live cache words. Audit deliberately forced rejection and wrong predictions separately on validation, including cache restart. Any failed equality disqualifies a matching-quality claim. Approximate draft projections are never final readouts.
* Time two fixed seven-arm cohorts to keep co-resident caches within one H100. Both include native and Fused on identical prompts. Time each cohort alone on the host. For each timing endpoint randomize prompt order and cycle through balanced arm positions, then replay each prompt in the opposite order. Use warm 32-token requests. The split endpoint synchronizes at prefill and the uninterrupted endpoint includes the final host ID transfer. Retain all repetitions, guard costs, rejection and replay. Setup and memory are separate.
* Rank qualifying ideas by equal weight across the three workloads of median paired percentage saved per complete request versus original. For each contrast also report decoder step time, paired differences in milliseconds, speed ratio, and a pointwise 95% interval with 20,000 bootstrap resamples of intact prompt or batch groups. A gain over original can come entirely from shared code. Credit a numerical ingredient only when its paired control supports that conclusion. Report workload-level and multiple-comparison sensitivity. The two cohorts do not give a direct head-to-head comparison of different rows. Overlapping intervals do not establish an ordering.
