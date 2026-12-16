# E00 · Dense decoding

**Where could reuse save time?**

Each pass revisits the same 24 layers. A normalized vector of width 2,048 enters two projections of width 5,632. Only their weights repeat. Their inputs depend on earlier computation.

![One cached token → Shared stack × 4 → Pass 4 logits. Inside each layer → Gate & up → SwiGLU → down.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Replay identical token IDs with a fresh dense prefill. Synchronize each decode step. In a separate eight-token replay, mark both projections using CUDA events and count the calls.

## How to interpret the result

Compare median and tail latency across contexts. Estimate the eligible time fraction $f$ from passes 2–4. Even free corrections could save only that fraction under an additive time model. Hooks can inflate the profile, so use the clean replay for timing.

## Evidence

On a Kaggle Tesla T4 in BF16, the dense model took **120.56 ms/token** at batch one after 512 prompt tokens. The 95% bootstrap interval for the median was 120.22–120.87 ms/token. The pooled 95th percentile was 125.31 ms/token. Mean throughput was 8.26 tokens/s and median prefill took 2.55 seconds.

![Median and 95th percentile per replay](replays.svg)

*Each pair describes 64 synchronized steps. The dashed line marks the median across all 1,280 steps. One seed, one GPU session, five warm-ups excluded. The interval resamples entire replays 10,000 times. It describes timing variation on this fixed input.*

The tail varied more than the typical step. For this particular workload, the proposed 10% improvement would require a median at or below 108.50 ms/token. Re-measure dense decoding alongside each candidate.

**Partial run.** Full 8,192-token prefill exhausted GPU memory. The batch-four case and separate profile never ran. E00b will split the prompt into chunks and retain all previous keys and values.

[PDF](replays.pdf) · [Plot script](../../analysis/plot_short.py) · [Timing CSV](../../runs/ouro-decode-955659d4f3/timing.csv) · [Raw steps](../../runs/ouro-decode-955659d4f3/timing-raw.json) · [Environment](../../runs/ouro-decode-955659d4f3/environment.json)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)

Code that ran is in [code/](code/). The recorded commit is in [SOURCE.md](SOURCE.md).
