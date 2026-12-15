# Five numerical methods for four-pass Ouro-1.4B

**All five implementations beat original four-pass Ouro on all three H100 workloads.** LDL rounding ranked first by mean paired request saving at **82.91%** (95% interval 82.75% to 83.24%). It saved 91.11%, 74.11% and 83.51% at 1×512, 1×8192 and 4×512, respectively. Against its own control, ordinary INT8 rounding, the mean saving was −0.053% (95% interval −0.184% to 0.069%). The ranking describes observed means across two separately timed groups of methods. The first four mean estimates differ by less than 0.06 percentage points and their intervals overlap.

[Two-page brief](Ouro-five-ideas.pdf) · [Results and intervals](Results.md) · [Novelty](Novelty.md) · [Numerical methods](Mathematics.md) · [Costs](Costs.md) · [Reproduce](Reproduce.md)

Each benchmark uses a warm pretokenized request with 32 generated tokens per row. The original, unmodified BF16 model is the speed and quality baseline. The optimized Fused decoder is a secondary comparison. Every speculative variant still uses four passes to verify the output. The shared implementation overlaps work on several positions and reuses the weights. The measured controls indicate that this shared work explains most of the speed difference from the original.

## What did the numerical ingredient earn?

**None of the five showed a clear full-request improvement over its own matched control.** The pointwise 95% intervals included zero for all 15 comparisons and all five averages. This leaves small effects unresolved. The largest estimated mean saving from the numerical choice itself was 0.163% for rank truncation against the full map (95% interval −0.090% to +0.342%). [Intervals and robustness](Results.md)

**Practical choice for a long-running service.** I would test ordinary nearest-rounded INT8 for the provisional readout first. Its paired request savings against Fused were 0.691%, 0.348% and 0.459% in the same workload order. The six-comparison sensitivity intervals remained positive. The packed draft adds 96.19 MiB of weights and scales. The extra setup cost exceeded the aggregate warm savings over each measured panel. Short sessions could favor Fused. [Control diagnostics](Controls.csv) · [Setup and recovery](Costs.md)

**Most interesting numerical result.** A kernel fit to early and final states from the prompt prevented some speculative rework. Across 35 short and 21 long singleton groups it used 17 and five fewer stack sweeps than simple voting, respectively. With batches of four it needed 65 row restorations versus 52. This helps explain why better prediction at some depths did not consistently save wall time. [Work counts](Ablation-work.csv)

![Paired request savings versus the original and the matched control](figs/request-savings.svg)

**How to read the chart.** Positive values are faster. Each symbol is the median paired percentage saved per complete request. The left panel compares implementations with original Ouro. The right isolates the effect of replacing the matched control named below. Whiskers show pointwise 95% intervals from 20,000 resamples of intact prompt or batch groups. Both timing orders are kept. Scales differ. The intervals for the means use 50,000 resamples stratified by workload. [Measurements](Five-methods.csv) · [Vector PDF](figs/request-savings.pdf)

## Best to worst by mean full-request saving

| Rank | Method | Matched control | 1×512 ms | 1×8192 ms | 4×512 ms |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 1 | LDL rounding | Nearest INT8 | 3.582 | 6.563 | 6.451 |
| 2 | Prefix kernel ridge | Kernel vote | 3.605 | 6.565 | 6.516 |
| 3 | Two-sided gap projection | Rank-128 residual | 3.606 | 6.584 | 6.464 |
| 4 | Rank-128 residual | Full ridge | 3.596 | 6.596 | 6.443 |
| 5 | Vocabulary leverage | Probability mass | 3.671 | 6.671 | 6.721 |

The ranking gives each workload equal weight. The table shows the separate decode-step endpoint, in milliseconds per step of the whole batch. [Ranked request results](Ranking.csv) · [Wall time and prefill](Implementations.csv)

## Quality and limits

Original Ouro and all five methods got **3,355 of 6,272** unique teacher-forced targets correct (53.4917%, perplexity 8.76308). Every top-1 prediction matched. Feeding generated tokens back into the decoder also produced 6,272 matching greedy choices. All checked logit and live key/value cache words matched. No timed request required fallback in the 5,096 measured calls including controls and both timing endpoints. All 15 forced restarts recovered correctly. The tests establish agreement for these inputs and this BF16 implementation. [Per-method scores](Quality.csv) · [Stress cases](Stress.csv)

The 91 groups contain 196 rows with no overlapping token windows. The 35 short singleton prompts came from three articles, one of which touched 18 prompts. The intervals condition on this sample. Earlier projects also used this public corpus. Dropping each of the 57 articles in turn ranked LDL rounding first in 55 of 57 recalculations. Between-cohort rankings are descriptive, since each seven-arm run has its own original and Fused measurements. [Article sensitivity](Article-sensitivity.csv)

## How novel are the ideas?

**No new numerical algorithm is established.** [QuIP](https://arxiv.org/abs/2307.13304) already uses LDL error feedback. [OQER](https://arxiv.org/abs/2612.20204) has a close two-sided margin objective. [LoopSpec](https://arxiv.org/abs/2609.17184) and [WaveFront Decoding](https://arxiv.org/abs/2609.23033) cover recurrent speculation. Potential application-level distinctions include the exact prompt-local depth pairs, the final-token metric used for a pass change, and the particular singular-space vocabulary statistic. The defensible result is the controlled experiment. [Per-method comparison](Novelty.md) · [Course and papers](Sources.md)

The proposed previous-score certificate with a subspace bound eliminated 3.605% of 64-row groups even with a free exact threshold. A prior-score norm bound eliminated 0.542% and static PCA eliminated none. The projected test required at least 6.657% of one dense head in extra reads under the traffic model. Prior work already covers transported low-rank radii. The screen rejected this mechanism before deployment. [B1 evidence](evidence/ef53c741-8dad-4ab4-9780-6b0c2da3525c/result.json) · [Prior work](https://doi.org/10.5281/zenodo.23147446)

## Study record

The campaign stopped after two frozen timing cohorts. No further hypothesis or parameter search was undertaken on the test split. The archive contains 20 screens and validation implementations, three references, four quality and stress jobs, and two timing runs. [Design](Design.md) · [Frozen choices](Finalists.md) · [Predictions](Hypotheses.md) · [What changed after each batch](Batches.md) · [29-run ledger](Ledger.csv) · [Code snapshots](Source-index.json)
