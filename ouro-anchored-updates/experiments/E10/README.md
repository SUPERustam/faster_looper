# E10 · End-to-end evaluation

**Does the method help real decoding?**

A lower local rank is useful when it preserves behavior through all subsequent layers and improves wall-clock time.

![Identical prefixes → Paired replays → Latency & memory. Free generation → Score answers → Quality & length.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Freeze the selected configuration before opening the test panel. Compare dense, direct, anchor-only and corrected variants. Separately report a genuine reduced-depth control and compatible low-bit control if available.

## How to interpret the result

Look for a 10% reduction in median latency with a paired interval supporting improvement. Report p95 and throughput. Flag relative perplexity increases above 1% or GSM8K accuracy losses above two percentage points.

## Evidence from two H100s on JH

**The selected correction missed the speed and quality targets.** No corrected variant qualified on validation. The exploratory comparison used anchored input PCA at rank 256 on pass 2 alone in all 24 layers. It kept the other three passes dense. The direct and reuse controls used the same schedule.

![Changes from four-pass dense decoding on two H100s](../../jh-comparison.svg)

*Lower is better in both panels. The reference is four dense passes. Panel (a) uses a 512-token prefix, batch one and 20 paired 64-step replays. Panel (b) uses 48 held-out WikiText-2 articles. Whiskers show paired 95% bootstrap intervals across replays within GPU or across articles. Some are narrower than the markers. Single seed, two H100s, BF16.*

[Vector PDF](../../jh-comparison.pdf) · [Plot script](../../analysis/plot_jh.py) · [Timing CSV](../../runs/e05-e10-d60g2mcf/test-timing.csv) · [Test quality](../../runs/e05-e10-d60g2mcf/test-quality.csv)

Median decode latency rose from 49.07 to 53.62 ms/token on the primary workload. The slowdown persisted with 8,192 cached tokens (+9.62%) and with four sequences at 512 tokens (+9.90% per batch step). Test perplexity rose from 8.97 to 11.68. Reusing the first-pass projections alone gave lower latency and lower perplexity than adding the rank-256 correction. Three dense passes had the fastest median but also exceeded the quality limit.

### GSM8K scoring limitation

Each configuration generated up to 256 greedy tokens for each of 1,319 questions. The scorer required a number after four hash marks and counted unparsed answers as misses. Dense decoding scored 36 correct (2.73%) with 54 parseable responses. The pass-2 correction scored 6 correct (0.45%) with 8 parseable responses. This strict score includes compliance with the answer format. It cannot isolate a change in mathematical reasoning. The speed and perplexity measurements already rule out this candidate under the study criteria.

[GSM8K scores and parsing coverage](../../runs/e05-e10-d60g2mcf/gsm.csv) · [Frozen selection](../../runs/e05-e10-d60g2mcf/selection.json) · [Run summary](../../runs/e05-e10-d60g2mcf/summary.json)

## Tesla T4 pass-two confirmation

**Does pass-two reuse or a rank-32 correction accelerate four-pass Ouro while preserving next-token quality?**

![Separate timing and quality workloads](method-pass-two.svg)

Both interventions affect only the feed-forward gate and up projections in pass two. Anchor reuse takes the pass-one projections. Anchored PCA adds a low-rank correction fitted to the residual. Both run the dense first pass, all four recurrent passes, and the same chunked prefill. [Vector PDF](method-pass-two.pdf)

Use batch sizes 1 and 4 at 512 cached tokens and batch size 1 at 8,192. Compare dense, reuse, and rank-32 correction in five paired rounds of 32 tokens per workload after two warm-ups. Separately measure next-token quality across 32 WikiText-2 test articles disjoint from the original eight, with 16 predictions per article following a 128-token prefix. All runs in this notebook used one Tesla T4 and BF16.

| Cached context | Batch | Dense ms/step | Reuse ms/step | Rank-32 correction ms/step |
|---:|---:|---:|---:|---:|
| 512 | 1 | 121.23 | 120.15 (−0.89%) | 128.75 (+6.21%) |
| 8,192 | 1 | 316.52 | 311.61 (−1.55%) | 313.28 (−1.03%) |
| 512 | 4 | 355.02 | 328.04 (−7.60%) | 333.75 (−5.99%) |

| Arm | Perplexity | Change vs. dense (95% interval) | Top-1 agreement |
|---|---:|---:|---:|
| Dense | 8.99 | Reference | 100% |
| Reuse | 9.67 | +7.56% (+3.87% to +11.57%) | 86.3% |
| Rank-32 correction | 10.16 | +13.00% (+8.13% to +18.51%) | 83.8% |

![Median decode latency across three workloads and held-out perplexity](../../runs/ouro-decode-f8ee713c46/confirmation.svg)

*Latency is per decode step. At batch four one step emits four token predictions. Quality was measured only at the separate 128-token inference setting. Bars and lines show point estimates from one seed and one GPU session. The quality intervals resample paired articles 10,000 times.*

Batch four gave the largest latency reduction. The 95% paired round-bootstrap interval was 7.48–7.67% faster for reuse and 5.92–6.07% faster for the correction. In that workload, p95 dropped from 358.44 to 330.75 ms/step with reuse and 336.65 ms/step with correction. At short context and batch one, reuse slightly increased p95 from 125.08 to 126.44 ms/step.

Neither method reached the 10% median latency reduction and 1% relative perplexity margin. Rank-32 correction was slower and less accurate than reuse in this study. Quality at 512 or 8,192 cached tokens, free generation, and cross-GPU variation were outside this confirmation.

[Timing CSV](../../runs/ouro-decode-f8ee713c46/timing.csv) · [Raw timing](../../runs/ouro-decode-f8ee713c46/timing-raw.json) · [Paired quality](../../runs/ouro-decode-f8ee713c46/quality-paired.csv) · [Interval script](../../analysis/summarize_confirmation.py) · [Figure PDF](../../runs/ouro-decode-f8ee713c46/confirmation.pdf) · [Comparison CSV](../../comparison.csv)

[T4 code](code/) · [T4 commit](SOURCE.md) · [Shared H100 commit and run](../../commits.md)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)
