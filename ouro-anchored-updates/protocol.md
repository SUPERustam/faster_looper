# Reproducing the comparisons

Use the [pinned checkpoint and implementation](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1). The Kaggle script verifies file hashes and checks the cache layout. Record GPU, dtype, PyTorch and Transformers versions per run. Use BF16 where supported and FP16 otherwise. Keep the pretrained weights fixed.

## Timing

Replay WikiText-2 tokens after dense prefill. Use batch one at 512 and 8,192 cached tokens and batch four at 512. Run five warm-ups and 20 measured repetitions of 64 decode steps with fresh caches. Alternate comparison order. Each time includes the synchronized forward pass through logits. Prompt processing is timed separately. Neither time includes sampling or tokenization. Throughput counts every row of a batch. Estimate 95% intervals by resampling paired repetitions, keeping the 64 steps together. A single GPU session does not measure variation across hardware.

## Calibration rules for E05 onward

- **Precision.** Use the model-weight dtype for captured activations, subtraction, thresholding, fit tensors, and saved factors. Use standard backend accumulation for tensor operations. Error and quality summaries may use FP32. The two-H100 run followed these rules. The Tesla T4 environment files record `calibration_dtype` as `torch.bfloat16`. The protocol text on those branches also says “with FP32 calibration.” The environment file is what that run used.
- **Samples.** Fit one factorization per physical layer using only the WikiText-2 calibration split. Pool teacher-forced decode inputs from passes 2–4. Keep each article in its assigned split, use seed 7, and keep pass one and prefill dense.
- **Inputs.** E05 fits uncentered $x_t$ directly and uses no residual threshold. E06 and E07 use $\Delta x_t=x_t-x_1$ from the same layer and token.
- **Rounding.** For each anchored delta vector, set $\Delta x_{t,i}$ to zero when $|\Delta x_{t,i}|\leq\epsilon_{\mathrm{dtype}}\operatorname{RMS}(\Delta x_t)$, using the RMS before rounding. The dtype epsilons are $2^{-7}$ for BF16 and $2^{-10}$ for FP16. Apply the same rule to calibration inputs, held-out projection inputs, and inference inputs. An all-zero vector stays zero.
- **Early E06–E07 panel.** Use 16 calibration, 8 validation, and 8 held-out test articles, with 128 prefix tokens and 16 replayed tokens per article. Compare ranks 32, 128, and 256 on passes 2–4. Timing uses batch one, a 512-token prefix, 32 decode steps, two warm-up rounds, and five measured rounds.

## Full numerical analysis

Use seed 7 and one article per prompt. Reserve 160 calibration, 48 validation and 48 test articles from separate WikiText-2 splits. Trace 64 teacher-forced single-token steps after 128 prompt tokens. For each layer fit a shared basis across passes 2–4 on calibration only. Compare ranks 16, 32, 64, 128, 256, 512 and 1024. Use zero for reuse and full width for algebra checks. Report unavailable error thresholds as unreached. Select schedules on validation only.

## Reading results

Local projection error uses a fixed dense input. Rollout KL compares dense and modified next-token distributions at the same prefix with independent caches. Perplexity is the exponential of mean next-token negative log likelihood. Use paired article resampling for quality intervals. Free-generation reasoning accuracy requires separate prompts and a fixed generation budget. Never infer task accuracy from projection error.

## Provenance

The checkpoint, data and projection utilities derive from the existing project pilot at commit f2e1c3dc66b68dfcb924d7417e7110484bde9d648af48a728b1ebbb1eea94942 (see source history for the exact revision). Earlier hardware timings are excluded. Regenerate the schematics with Python and Graphviz using `python analysis/guide.py /tmp/ouro-guide` from the study directory. Use a fresh output directory because this script also generates draft chapters.

## E00b · Fitting the long prompt

Split only the prefill into consecutive chunks of at most 512 tokens. Carry every layer and pass cache across chunks. An 8,192-token prompt still leaves 8,192 positions in each cache. This bounds the number of simultaneous attention queries while retaining the history. Compare time to first logits separately because chunking changes prefill cost. Keep this policy identical within each paired decode comparison.

## E01 · Activation changes

Use a smaller descriptive panel of 32 train, 16 validation and 16 test articles, sampled deterministically from separate splits. For each layer and later pass, record per-article median and p95 relative change and median cosine across 64 consecutive teacher-forced steps. Heatmaps show the median of the 16 test article medians. A later rank-fitting experiment uses its own calibration panel. These measurements do not use timing hooks or change the model projections.

## JH execution of E05–E10

The full study used two 80 GB H100s, BF16, PyTorch 2.11.0+cu128 and Transformers 4.57.1. The source snapshot was 826e24b. Each GPU processed half the articles and fitted alternate layers on pooled calibration traces. Both GPUs timed each variant against their own dense reference. Trace inputs used a 128-token prefix and 64 teacher-forced steps. All pass schedules and allocations used anchored input PCA with rank 256 or the equivalent total rank.

The validation timing screen used 512 prefix tokens, batch one, 32 steps, two warm-ups and five measured repeats per GPU. E10 used five warm-ups and ten measured repeats per GPU per case, for 20 paired rounds in total. The setup kept the shared factor bank resident when measuring peak memory. The candidate was frozen before scoring the test panel. With no corrected candidate within 1% of dense validation perplexity, the exploratory selection minimized validation KL. The three-pass control executed only three passes including during prefill. The environment lacked a compatible low-bit control.

[Run configuration](runs/e05-e10-d60g2mcf/environment-0.json) · [Variants](runs/e05-e10-d60g2mcf/variants.json) · [E10 results](experiments/E10/README.md)
