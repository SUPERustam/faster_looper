# E00b · Fitting the full prompt

**Can a smaller attention workspace preserve the whole history?**

![Two consecutive chunks retain the keys and values from the first](method.svg)

A single attention score matrix for 8,192 queries and 8,192 keys has 67 million entries per head. With 512 queries at a time, the largest score matrix has one sixteenth as many entries. This estimate applies to score storage only. The KV cache still holds all 8,192 positions.

For a chunk beginning at zero-based position $s$, query $i$ can read key $j$ exactly when $j \le s+i$. Counting from zero again would incorrectly hide earlier keys. The small CPU check compares whole prefill to chunk sizes 1, 3 and 7 on a seven-token prompt. The full checkpoint check compares the next-token logits after a split prompt before benchmarking.

## Evidence

The Tesla T4 completed all 75 replays in BF16. The 8,192-token workload used 9,627 MiB of peak allocated GPU memory. Chunked prefill passed the short-input checkpoint check with 1.414% maximum relative next-token logit difference across the two tested rows.

| Context | Batch | Median decode (ms/step) | P95 (ms/step) | Tokens/s | Median prefill (s) | Peak (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 117.29 | 125.72 | 8.44 | 2.13 | 3,196 |
| 8,192 | 1 | 315.97 | 317.39 | 3.16 | 53.17 | 9,627 |
| 512 | 4 | 351.60 | 355.80 | 11.37 | 9.05 | 4,546 |

![Baseline decode time and gate/up projection profile](../../runs/ouro-decode-436f5ee755/baseline.svg)

*Left shows the median and the 95% bootstrap interval over 20 measured replays per workload, one seed, with 64 timed steps per replay. Right shows one separately instrumented eight-token replay at batch one and 512 cached tokens. Other time includes instrumentation overhead.*

The gate and up projections in passes 2–4 accounted for 13.0% of the instrumented short-context replay. Under an additive model, a 10% overall improvement would require removing about 77% of that measured time before accounting for the cost of anchor reuse. This is a rough guide from one instrumented workload. The short-input logit check does not establish numerical parity at 8,192 tokens.

[Results CSV](../../runs/ouro-decode-436f5ee755/timing.csv) · [Raw replays](../../runs/ouro-decode-436f5ee755/timing-raw.json) · [Profile](../../runs/ouro-decode-436f5ee755/profile.json) · [Figure PDF](../../runs/ouro-decode-436f5ee755/baseline.pdf)

[PDF](method.pdf) · [Baseline](../E00/README.md) · [Protocol](../../protocol.md)

Code that ran is in [code/](code/). The recorded commit is in [SOURCE.md](SOURCE.md).
