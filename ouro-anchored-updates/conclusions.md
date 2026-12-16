# Ouro-1.4B anchored projection study

**The Tesla T4 study found workload-dependent speed gains from pass-two anchor reuse, alongside a quality loss above the study margin.** The rank-32 correction was slower and had worse next-token quality than reuse alone. The largest measured reduction was 7.60% in median decode step time at batch four and 512 cached tokens. Perplexity increased by 7.56% on the separate holdout workload. The study targets were 10% lower median latency and at most 1% higher perplexity. [Confirmation report](experiments/E10/README.md) · [Comparison CSV](comparison.csv)

| Question | Result |
|---|---|
| How much dense computation was available to remove? | Passes 2–4 gate and up projections accounted for about 13% of one separate instrumented short-context replay. [E00b](experiments/E00b/README.md) |
| Did direct low-rank compression help? | The direct PCA and output-weighted controls were slower than their own dense references. Output weighting reduced local projection error but worsened perplexity versus PCA. [E05](experiments/E05/README.md) · [E07](experiments/E07/README.md) |
| Did anchored correction help across passes 2–4? | All nine variants were slower than the dense reference and had worse perplexity than anchor reuse alone. [E06](experiments/E06/README.md) |
| Which pass was least sensitive? | Pass two had the smallest validation perplexity increase among the tested single-pass rank-32 corrections. [E08](experiments/E08/README.md) |
| Did redistributing rank help? | The mean-rank-32 budget yielded uniform rank. At mean rank 64, reallocation reduced the local validation objective and increased held-out perplexity. The latency difference was within repeat variation. [E09](experiments/E09/README.md) |

The local error calculations use inputs traced from dense inference. In rollout, an inaccurate projection changes downstream states and cached values. This distinction explains why local error and end-to-end perplexity must both be measured. The study did not isolate which operation caused the measured overhead of the correction.

The T4 confirmation covers one Tesla T4, one seed, and teacher-forced next-token scores. The quality panel uses contexts of roughly 128 tokens. Timing uses 512 and 8,192 cached tokens. Free-generation reasoning, a reduced-depth or low-bit comparator, and cross-hardware results were outside that confirmation. E01–E04 remained skipped.

## Two H100s

The later screen on two H100s also missed the 10% latency and 1% perplexity targets. No corrected variant stayed within 1% of dense validation perplexity. On the held-out test, reusing the first-pass projections beat the selected rank-256 correction on both latency and perplexity. The measurements, the GSM8K scoring limit, and the figure are in [E10](experiments/E10/README.md).
