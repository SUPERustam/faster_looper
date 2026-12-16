# E08 · Pass sensitivity

**When should corrections be applied?**

An early perturbation can affect subsequent recurrent states. A later one has fewer opportunities to propagate.

![Pass 1 dense → Pass 2 or 3 → Pass 4 readout. Same rank → Change schedule → Compare logits.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Hold rank and targeted layers fixed. Test pass four, two and three individually. Then evaluate all nonempty combinations using validation prompts and independent caches.

## How to interpret the result

Compare the combined error to the individual errors. Interactions can make a schedule perform differently from the sum of its parts.

## Tesla T4 screen

On a Tesla T4 in BF16, every single-pass correction was slower than dense decoding. Pass two was least sensitive on this 128-token validation panel.

| Modified pass | Median decode (ms/token) | Validation perplexity | Top-1 agreement |
|---|---:|---:|---:|
| Dense | 125.65 | 9.75 | 100% |
| 2 | 132.62 | 10.73 | 85.9% |
| 3 | 132.75 | 11.39 | 79.7% |
| 4 | 132.99 | 23.41 | 53.1% |
| 2–4 | 146.63 | 383.92 | 21.9% |

![Validation perplexity and measured decoding latency by recurrent pass](../../runs/ouro-decode-76ae91915b/pass-comparison.svg)

*Timing uses five measured rounds of 32 tokens at batch one and 512 cached tokens. Quality uses eight validation articles. The figure shows point estimates from one seed and one GPU session.*

In this panel, pass-two reuse alone scored 9.99 perplexity, compared with 10.73 after adding the rank-32 correction. Reuse-only timing was not collected. Applying the correction in all three passes caused much greater loss than any single-pass intervention. This suggests that single-pass measurements are insufficient to predict the combined schedule.

[Raw timings](../../runs/ouro-decode-76ae91915b/timing-raw.json) · [Pass-two quality](../../runs/ouro-decode-76ae91915b/quality-pass-2.csv) · [Pass-three quality](../../runs/ouro-decode-76ae91915b/quality-pass-3.csv) · [Pass-four quality](../../runs/ouro-decode-76ae91915b/quality-pass-4.csv) · [Combined quality](../../runs/ouro-decode-76ae91915b/quality-passes-2-4.csv) · [PDF](../../runs/ouro-decode-76ae91915b/pass-comparison.pdf)

## Evidence from two H100s on JH

At rank 256, correcting only pass 2 gave the lowest validation perplexity among the seven schedules, 11.24. Pass 3 alone gave 12.15, pass 4 alone 30.32 and all three later passes 5,408.41. All 36 alternatives missed the 1% limit. The pass-2 candidate advanced to E10 under the exploratory minimum-KL rule.

[Local projection errors](../../runs/e05-e10-d60g2mcf/validation-local.csv) · [Validation quality](../../runs/e05-e10-d60g2mcf/validation-quality.csv) · [Validation timing](../../runs/e05-e10-d60g2mcf/validation-timing.csv) · [Held-out comparison](../E10/README.md)

[T4 code](code/) · [T4 commit](SOURCE.md) · [Shared H100 commit and run](../../commits.md)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)
