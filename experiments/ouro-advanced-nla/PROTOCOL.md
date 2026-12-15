# How to read the measurements

[Main results](README.md) · [Methods](METHODS.md) · [Experiments and controls](experiments.csv)

## Input identity and reuse

We started from the exact published results commit `f2e1c3dc66b68dfcb924d7417e7110484bde9d648af48a728b1ebbb1eea94942` on `tishran/ouro-in-forward-benchmark`. The historical ledger and results served as read-only controls. Weight, tokenizer, model code and WikiText-2 raw train, validation and test files were present and passed their pinned checksums. No replacement was required. [Input digests](inputs.json) record the versions, the reusable decoder file digests, the candidate module digest and earlier evidence digests. The SHA-256 experiment commit identifiers are provenance for local implementation snapshots. This branch publishes results, aggregate evidence, timing samples and verification code. The run IDs link the tables to the data in this directory.

The experiment controller records an immutable configuration hash and reserves that key before GPU allocation. A live or completed key blocks another measurement. All four initial hypotheses used separate H100 80 GB devices. A per-device lock and physical identifier verified GPU ownership. Four preliminary validation attempts stopped because a process ID inside a container differed from its driver-visible ID. They produced no quality or timing measurement. The replacement check binds the sole driver process on the locked device and verifies it throughout. Each retry retains the failed identifier.

## Splits and accuracy

| Evidence | Source | Use |
|---|---|---|
| Calibration | 256 train articles, 16,384 boundary vectors per pass | Fit bases, transition models, regularization and reference query distributions. |
| Validation | 32 validation articles, 2,048 labeled positions for the reconstruction tests | Select the candidate and reject costly branches. |
| Attention screens | Four independent streams per split, eight pass/layer/head choices, 32 causal query steps per stream and choice | Inspect 1,024 query-head positions per context. Short prompts end at the same locations as the long prompts. The positions are correlated. |
| Historical test panel | Earlier 32-article pilot, 64 labels per article | Reproduce the published score in its original batch-8, context-128 arrangement. |
| H, I, J | Three new sets of 32 articles each | Frozen confirmations and matched prompt timings. |
| Whole test stream | All 62 articles in the test file | Score every text target after the first token. Never tune on these scores. |

Earlier studies had exhausted eligible unused test articles. H, I and J therefore use previously unselected **training-split** articles held out from every fit in this campaign. Their SHA-256 digests are disjoint from one another, the 320 [pilot articles](pilot-articles.json) and all previously published panels. The union of these historical identifiers has 544 members. The 96 held-out articles test generalization within this benchmark. They do not establish that the text was absent during checkpoint pretraining.

To score a fresh article, use 128 tokens of its own history, preceded by text from other articles when needed. Predict the following 32 tokens on H and J, or 64 on I. Replay the same labels at all three workloads. Thus each workload has 4,096 targets, with shared labels across shapes. The projected path was checked on all three sets. The full-width control was added on J. Original and optimized baselines were paired on each shape. [Scores](quality.csv)

### Complete test-stream protocol

Use the pinned tokenizer without added special tokens. Reconstruct the article sequence using the repository's [article reader](../../data.py). Start with an end-of-sequence token, concatenate tokenized articles in file order and append an end-of-sequence marker after each. [The manifest](test-stream.json) records every document hash, offset, length, group start and the complete int64 token-stream digest.

Let i be the position of the first target of a window. Prefill c tokens at positions i−c−1 through i−2. Input position i−1 for the first prediction, then append true inputs one token at a time for 512 predictions. Start with i=2, c=1 and batch one. Advance i by 512, set c=512 and group up to eight such windows per batch. Reset the live cache per window. Exclude duplicated last-batch rows and end padding. Histories can cross article boundaries. The test is a specified strided incremental protocol, so compare scores only under matching tokenization and context resets.

The stream has 302,011 tokens including separators. We compared logits on 302,009 positions. Removing 62 synthetic targets gives 301,947 text predictions. Each of the 75 groups belongs to one of four disjoint shards by its index modulo four. The first 512 positions had been measured in a previously interrupted audit. We repeated them for the new engines and [checked the overlap](jobs/8e513d5b-d61a-4ea1-839d-bdfe8475e160/overlap.json) with the archived controls. All recorded differences were zero.

Compute perplexity as the exponential of summed negative log likelihood divided by the number of scored text targets. Accuracy is correct top-1 predictions divided by that same count. Agreement compares the top prediction with original four-pass Ouro, even where the target is missed. We compare every vocabulary logit after conversion to FP32, compare active key and value tensors, and check guard margins. Group summaries store NLL sums, correct counts, matching counts and drift maxima per article or group. [The verifier](verify.py) reconstructs the target mask, counts and score from these summaries. It checks full coverage and disjointness. Raw text, model weights, activations, token sequences, process identifiers and host paths stay outside the publication.

For uncertainty, sample 62 articles with replacement 20,000 times, retaining their target counts, and compute token-weighted ratios with the same draw for both programs. The paired differences are identically zero when every measured output agrees. This is a property of the sample. It cannot certify every future input. Absolute score intervals still reflect variation across articles. The historical trace and held-out article panels use 10,000 paired article resamples and seed 42. For the complete stream, the seed is 998. The earlier pilot panel is a subset of the full test source, so its counts are never added to the test total.

## Paired latency

Each program decodes a fixed 32 steps with real KV caches, unless the measurement specifically says 128 steps. Context c denotes c prefilled tokens plus one last prompt token that starts generation. Batch four generates four tokens per batched step. Report milliseconds per step, and compute throughput as 1,000 times the batch size divided by the median step time. Every comparison uses the same prompts, shape, step count and physical GPU. Prompt tensors are already on device. Timed outputs include conversion of all generated IDs to host lists. The sampled CPU wall clock is synchronized to the GPU.

1. **Warm decode.** A first request builds the decoder and graphs. On the following 16 paired trials per shape, measure the request and its prefix construction separately, then divide the difference by 32. The step estimate includes request dispatch, extra initialization of cache rows, safety checks, cache updates, token selection, host transfer and any fallback.
2. **Whole warm request.** Run ten separate paired trials without hooks or an intervening timing synchronization. These capture prefix construction, generation and transfer in one interval. The whole-call measurement is the service comparison used here. Both stages omit tokenizer, checkpoint I/O and network time.
3. **First use.** The first calls from the shared-process trial exclude packing and can share initialization. The first optimized method can pay for shared kernels and the activation table. Report those samples as diagnostic observations. A separate fresh-process study compares arms with the table, packing and graph capture charged to each optimized request. Its operating system and compiler caches may be warm. Model verification and loading are recorded separately.

Order is randomized within pairs of successive trials, with the second order reversed. Prompts rotate over the same article pool. Timing intervals resample paired trials, using 20,000 bootstrap medians and seed 217. The estimate is the median of 100 × (1 − candidate time / control time) within paired prompts. It differs from subtracting independently computed medians. Intervals describe within-run timing variability. They are pointwise intervals across prompts and executions, with no adjustment for multiple comparisons or estimate of between-machine uncertainty. Repeated prompts across experiments are repeated measurements.

The isolation check takes an exclusive host lock. It checks that there are no other GPU processes at admission, at each paired trial and on completion. Panels H, I and J ran on physical GPUs 2, 1 and 0, respectively. A matched 1 × 8192 comparison reuses J on GPU 3, with another order seed. It tests device sensitivity and adds no fresh text. Independent validation jobs use separate GPUs but can overlap on one host. The individual timing JSON files include order, durations, fallback counts, memory, and SHA-256 digests of the full generated ID arrays. Equality is checked against the original before exporting. A digest covers compact JSON of the integer array in batch-major order. Diagnostic ablations without native use the reusable baseline.

### Memory and cold starts

Memory is peak CUDA allocation in MiB, including the loaded model. The paired process keeps multiple pools. The instrumented warm sample subtracts the measured retained allocations of the other pools. Raw process peaks and retained pool sizes are preserved for review. These allocator measurements exclude reserved but unallocated device memory. For the cold-start study, each process holds a single engine and reports both first and second request peaks.

Fresh-process comparisons launch one process per program and prompt under a single exclusive host lock. A four-order balanced Latin square assigns every engine to each position once per shape. Each process starts without packed row views, lookup tables, or captured graphs. It runs one first request and repeats the request once. For every prompt, the starting and repeated generations must agree within a program and across all four programs. The small number of fresh starts supports descriptive medians and raw ranges. It does not justify a precise cold-start speed claim.

## Offline verification

From this directory, run `python3 verify.py` with NumPy installed. Verification checks the file manifest, configuration hashes and retry links, per-article quality, full-stream target counts, timing medians, pointwise intervals, observed generation equality, and published baseline scores when the adjacent earlier report is present. It needs no GPU. Recomputing model outputs from weights is a separate task.
