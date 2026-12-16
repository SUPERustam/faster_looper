# Reproducing the comparisons

Use the [pinned checkpoint and implementation](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1). The Kaggle script verifies file hashes and checks the cache layout. Record GPU, dtype, PyTorch and Transformers versions per run. Use BF16 where supported, otherwise FP16, with FP32 calibration. No weight training.

## Timing

Replay WikiText-2 tokens after dense prefill. Use batch one at 512 and 8,192 cached tokens and batch four at 512. Run five warm-ups and 20 measured repetitions of 64 decode steps with fresh caches. Alternate comparison order. Each time includes the synchronized forward pass through logits. Prompt processing is timed separately. Neither time includes sampling or tokenization. Throughput counts every row of a batch. Estimate 95% intervals by resampling paired repetitions, keeping the 64 steps together. A single GPU session does not measure variation across hardware.

## Numerical analysis

Use seed 7 and one article per prompt. Reserve 160 calibration, 48 validation and 48 test articles from separate WikiText-2 splits. Trace 64 teacher-forced single-token steps after 128 prompt tokens. For each layer fit a shared basis across passes 2–4 on calibration only. Compare ranks 16, 32, 64, 128, 256, 512 and 1024. Use zero for reuse and full width for algebra checks. Report unavailable error thresholds as unreached. Select schedules on validation only.

## Reading results

Local projection error uses a fixed dense input. Rollout KL compares dense and modified next-token distributions at the same prefix with independent caches. Perplexity is the exponential of mean next-token negative log likelihood. Use paired article resampling for quality intervals. Free-generation reasoning accuracy requires separate prompts and a fixed generation budget. Never infer task accuracy from projection error.

## Provenance

The checkpoint, data and projection utilities derive from the existing project pilot at commit f2e1c3dc66b68dfcb924d7417e7110484bde9d648af48a728b1ebbb1eea94942 (see source history for the exact revision). Earlier hardware timings are excluded. Regenerate the schematics with Python and Graphviz using `python analysis/guide.py` from this study folder.

## E00b · Fitting the long prompt

Split only the prefill into consecutive chunks of at most 512 tokens. Carry every layer and pass cache across chunks. An 8,192-token prompt still leaves 8,192 positions in each cache. This bounds the number of simultaneous attention queries while retaining the history. Compare time to first logits separately because chunking changes prefill cost. Keep this policy identical within each paired decode comparison.

## E01 · Activation changes

Use a smaller descriptive panel of 32 train, 16 validation and 16 test articles, sampled deterministically from separate splits. For each layer and later pass, record per-article median and p95 relative change and median cosine across 64 consecutive teacher-forced steps. Heatmaps show the median of the 16 test article medians. A later rank-fitting experiment uses its own calibration panel. These measurements do not use timing hooks or change the model projections.
