# Ouro advanced NLA

**The decoder got a little faster while keeping the same predictions.** The 16-coordinate variant saved **0.71–1.74% per warm decode step** and **0.63–1.78% per whole warm request** over the [published reusable decoder](../ouro-nla/METHODS.md#method-1). It kept all four passes. The four original numerical shortcuts failed the initial quality or cost checks.

On the complete WikiText-2 test stream, it matched original four-pass Ouro on **all 301,947 scored targets**, including the 138,128 targets on which the original prediction was wrong. Perplexity was **8.23157** and next-token accuracy was **54.2542%** for each of the four programs. [Full test results](test-summary.json)

[One-page scoreboard](SCOREBOARD.pdf) · [Timing and uncertainty](TIMING.md) · [Methods and negative findings](METHODS.md) · [Evaluation protocol](PROTOCOL.md) · [Experiment ledger](experiments.csv)

## How much faster?

Three disjoint article panels, each on a different isolated H100. Entries are ranges of panel medians. Time is milliseconds per batched autoregressive step, lower is better. The two middle savings columns use the **reusable** decoder as baseline. The last column compares the candidate with the **original** decoder.

| Batch × context | Original ms | Reusable ms | Projected ms | Decode saved | Whole request saved | Decode saved vs original |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 512 | 41.95–43.52 | 6.95–6.98 | 6.83–6.86 | **1.54–1.74%** | 1.21–1.78% | 83.70–84.30% |
| 1 × 8192 | 42.23–43.30 | 9.84–9.87 | 9.74–9.75 | **1.00–1.35%** | 0.63–0.72% | 76.94–77.49% |
| 4 × 512 | 42.39–43.50 | 8.94–8.99 | 8.87–8.88 | **0.71–1.23%** | 0.74–0.85% | 79.02–79.62% |

The much larger gap to original Ouro includes earlier graph and kernel work. This study measures the remaining improvement over the reusable decoder. No method reached an additional 10% at matching quality.

![Percentage time saved by the projected version over the reusable baseline on three panels and workloads](savings.svg)

The 16-coordinate program was faster in **143 of 144 step pairs** and **88 of 90 whole-request pairs** across H, I and J. [Check sensitivity to order](TIMING.md#does-the-order-change-the-result)

Dots show the median within-prompt percentage reduction. Whiskers are pointwise 95% bootstrap intervals over 16 balanced warm decode pairs or 10 separate uninterrupted request pairs. Each prompt produces 32 steps. A whole request includes prefill, cache maintenance, checks, generation and host transfer. All nine whole-request intervals were positive. [Trial summaries](timing.csv)

## What made the difference?

The reusable decoder keeps a fixed attention tile for CUDA graph replay. Real keys and values occupy a growing prefix. Future rows need to be suppressed so they cannot affect the output. The new implementation stores the live row separately, uses the current key to bound the maximum valid score from below, and writes a negatively scaled 16-coordinate projection of the query into unused rows. It checks the bound at every step and retains native replay as a fallback.

**Most of the gain survived with all 128 coordinates.** The two store schedules and the choice of key are separated in a [five-way control](jobs/de17c372-3fb5-43c1-956f-53d6b7067c74/result.json). For the 1 × 8192 workload the smaller projection showed a further improvement per step on two isolated cards. We reused the same J prompts for the device replication. The extra whole-request benefit was inconclusive on the second card.

| Same long prompts | Projected vs reusable, step % | Projected vs full width, step % | Projected vs full width, whole % |
|---|---:|---:|---:|
| [GPU 0](jobs/f84294da-24a1-48ea-967a-c8dfcee7ac34/result.json) | 1.350 [1.267, 1.411] | 0.304 [0.216, 0.374] | 0.183 [0.026, 0.261] |
| [GPU 3](jobs/cb8d17a9-8131-4291-bd0d-205f4f5a3a7b/result.json) | 1.381 [1.210, 1.461] | 0.141 [0.054, 0.196] | −0.008 [−0.108, 0.177] |

The intervals above use paired 95% bootstrap resampling. The short-context width comparisons were inconclusive. The full decoder change has consistent timing evidence. Earlier studies also optimized Ouro, so the results carry no claim of priority. [Related work](METHODS.md#interpretation-and-related-work)

## Did the dataset scores stay the same?

All four programs scored **163,819 correct out of 301,947** across 62 articles. Every comparison had zero changed FP32 logit elements and zero measured live KV drift. The 95% paired article-bootstrap intervals for the change in accuracy, perplexity and mean negative log likelihood were [0, 0]. The absolute accuracy interval was [53.02%, 55.45%]. The absolute perplexity interval was [7.600, 8.942]. These findings concern the pinned model, stream layout, precision and hardware.

The complete test audit uses 512-step windows with a specific prefix reset policy. The earlier 32-article pilot under its original protocol also reproduced exactly, at 9.61810 perplexity and 52.0508% accuracy. Compare values within each protocol. [Pilot check](jobs/a4d328db-fb07-4f2b-b342-606b71d399be/result.json) · [Whole-stream protocol](PROTOCOL.md#complete-test-stream-protocol)

**Fresh checks.** H, I and J are 96 previously unused training-split articles set aside from fitting and selection. Cells show perplexity / next-token accuracy for the original, reusable and projected programs. The full-width control also matched on J. Labels within an article are reused across shapes.

| Panel | Targets per shape | 1 × 512 | 1 × 8192 | 4 × 512 |
|---|---:|---:|---:|---:|
| [H](jobs/d047ad60-4514-43bc-aaeb-8e8f275efad0/result.json) | 1024 | 6.4730 / 57.812% | 6.1585 / 58.887% | 6.4634 / 58.008% |
| [I](jobs/4c29a408-54e1-4a41-b020-26a7c8dd5fc8/result.json) | 2048 | 7.3949 / 55.273% | 6.9107 / 56.396% | 7.3876 / 55.518% |
| [J](jobs/61194dc2-8b41-4316-b0f6-19090a5b1b22/result.json) | 1024 | 7.0345 / 57.617% | 6.8974 / 58.301% | 7.0278 / 57.422% |

The projected variant also matched all **16,416 generated IDs** across the isolated timings, including first calls, repeated prompts and the matched long-context replication. There were no natural fallbacks in those timings. Deliberate rejection tests exercised native replay. [Quality table](quality.csv) · [Fallback evidence](jobs/7d6c5eb9-761e-4990-a995-e3e6864fe2bf/result.json)

## Cost to start

With a loaded checkpoint and a new process per arm, the median first 1 × 512 request took **1,864 ms original, 1,142 ms reusable and 1,139 ms projected**. Each optimized request paid for packing, the lookup table, graph capture, prefill and generation. There were four cold observations per arm and shape. Treat startup differences as descriptive. [Cold trials](TIMING.md#fresh-process-startup)

Warm peak allocated memory stayed within 0.13 MiB of the reusable decoder in the shared-process comparisons after adjusting for other resident pools. The projection leaves live cache capacity unchanged. [Memory by workload](TIMING.md#peak-memory)

## Reproduce the arithmetic

From this directory run `python3 verify.py` with NumPy. It verifies checksums, disjoint article identities, complete target coverage, article scores, pairwise medians, bootstrap intervals and generation digests. It needs no GPU. The archive contains measurement records and verification code. Model weights, raw articles and private execution files are excluded.

The base commit is `f2e1c3dc66b68dfcb924d7417e7110484bde9d648af48a728b1ebbb1eea94942`. The original results are [one directory over](../ouro-nla/README.md). [Model and data digests](inputs.json) · [Configuration and control ledger](experiments.csv) · [Score-screen details](prediction-screens.csv) · [SHA-256 manifest](SHA256SUMS)
