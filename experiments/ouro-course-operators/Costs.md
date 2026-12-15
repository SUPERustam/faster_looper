# Setup, memory and recovery costs

The headline endpoint is a warm pretokenized request with live KV. Input generation, loading weights, calibration, graph capture and warmups occur separately. Every projection, active readout, verification, correction, guard and any request-time fitting or retry is inside the endpoint. The absolute times below describe this JH process and are not estimates for another machine.

## Offline calibration and storage

* [LDL and ordinary INT8](evidence/ff9b463f-d17c-4857-8194-77df7f2b38b4/result.json). The margin factor and encoding took 74.28 ms, compared with 21.62 ms for nearest rounding and 184.10 ms with uniform weighting. Each packed head, including scales, uses 96.19 MiB. The weighted Gram factorization relative defect in float64 was 1.33e-15. Encoding timings are single observations in fixed order. They exclude training-split trace collection and file serialization.

* [Rank and metric methods](evidence/16470bcd-dd73-4904-abcc-87b4d3739486/result.json). Preparing 65,536 prefill states and loading 1,792 generated states took 3190.99 ms. The combined full, isotropic and two-sided fit then took 331.12 ms. The regularized input moment had 1-norm condition number 334,144 and relative equation residual 2.56e-15. The two truncated fits retained 82.06% and 93.55% of the energy in their own metrics. These denominators differ. Each deployed transform uses 8 MiB for batch one or a folded 192 MiB alternate head for batch four. The saved float64 calibration maps remain offline.

* [Vocabularies](evidence/670d9775-96c9-4233-b41b-53dbf3798f25/result.json). Computing masses over 5,376 early states took 121.90 ms, with a further 205.68 ms for rank-128 spectral selection. The fitted subspace retained 79.84% of the energy. Counting training corpus frequencies separately took 4248.58 ms. An ordered half head uses 96 MiB of BF16 weights and 0.1875 MiB of 64-bit indices.

* [Prefix kernel](evidence/e4940084-c253-41f1-aa72-a66b64bf6220/result.json). The full prefix computation and 64 × 64 FP32 systems are rebuilt on every request. The maximum absolute entry of the validation inverse residual was below 0.000002 in the first checked request of each workload. The vote control also extracts the depth pairs. Cost and accuracy of the solver are separate from draft usefulness.

The one-time phases above are shared within a family. They do not form a sum for a single deployed method. Source trace production is recorded separately under R0. Results from concurrent screens are useful for rough precomputation cost only.

## What was measured at startup

The common optimized model loads before evaluation. Its initial load is outside the measurement. Each cohort separately loads and times a second original model and measures the shared packing and lookup tables. Both models reside on the GPU during timing. Arm construction includes private weight transfers and transformations. Graph build includes warmup. The first request is the first **after** this construction and build, and can be affected by the fixed construction order. No full cold-process speedup is claimed.

| Cohort | Original load ms | Original MiB | Base MiB | Pack and tables ms | Packed base MiB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | 3202.08 | 2736.38 | 2736.38 | 527.38 | 2736.51 |
| B | 3120.46 | 2736.38 | 2736.38 | 517.42 | 2736.51 |

### Per arm and workload

Construction and graph times are in milliseconds. “Resident” is the measured increment after construction and graph capture. “Build peak” is the peak increment over the same starting allocation. “Raw” is the highest process allocation observed for the arm while both models and all systems in its cohort were resident. “Adjusted” subtracts the other model and the direct resident increments of the other arms. All four memory columns are in MiB. Adjusted totals are estimates. They can retain allocator and workspace overhead, and do not replace a standalone memory measurement. The GPU allocator’s peak counter resets between requests. The ledger distinguishes the last reported allocator peak from the largest recorded peak across timed calls.

**Cohort A**

| Shape | Path | Build inputs | Graph | First request | Resident | Build peak | Raw | Adjusted |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1×512 | Original four passes | 0.0 | 0.0 | 1747.9 | 0.0 | 0.0 | 8632.6 | 3186.7 |
| 1×512 | Fused | 1.0 | 324.9 | 114.3 | 442.2 | 488.3 | 8214.5 | 3210.8 |
| 1×512 | Nearest INT8 | 216.6 | 249.5 | 115.7 | 506.4 | 552.5 | 8214.5 | 3275.0 |
| 1×512 | LDL rounding | 195.4 | 238.8 | 115.9 | 506.4 | 552.5 | 8214.5 | 3275.0 |
| 1×512 | Full ridge | 197.1 | 248.8 | 116.0 | 418.2 | 464.3 | 8214.5 | 3186.8 |
| 1×512 | Rank-128 residual | 192.0 | 243.0 | 116.2 | 418.2 | 464.3 | 8214.5 | 3186.8 |
| 1×512 | Two-sided gap projection | 203.0 | 244.0 | 116.5 | 418.2 | 464.3 | 8214.5 | 3186.8 |
| 1×8192 | Original four passes | 0.0 | 0.0 | 1746.3 | 0.0 | 0.0 | 49434.6 | 9437.8 |
| 1×8192 | Fused | 3.2 | 550.8 | 488.2 | 6174.0 | 6872.1 | 42798.5 | 8975.8 |
| 1×8192 | Nearest INT8 | 208.6 | 473.3 | 484.2 | 6270.2 | 6968.2 | 42798.5 | 9072.0 |
| 1×8192 | LDL rounding | 192.7 | 470.6 | 486.4 | 6270.2 | 6968.2 | 42798.5 | 9072.0 |
| 1×8192 | Full ridge | 195.1 | 477.2 | 486.6 | 6182.0 | 6880.1 | 42798.5 | 8983.8 |
| 1×8192 | Rank-128 residual | 193.3 | 479.9 | 489.6 | 6182.0 | 6880.1 | 42798.5 | 8983.8 |
| 1×8192 | Two-sided gap projection | 191.1 | 492.3 | 479.2 | 6182.0 | 6880.1 | 42798.5 | 8983.8 |
| 4×512 | Original four passes | 0.0 | 0.0 | 1488.2 | 0.0 | 0.0 | 17771.9 | 4459.2 |
| 4×512 | Fused | 1.5 | 208.2 | 255.3 | 1634.6 | 1808.8 | 16113.6 | 4435.7 |
| 4×512 | Nearest INT8 | 199.9 | 175.5 | 255.1 | 1730.8 | 1905.0 | 16113.6 | 4531.9 |
| 4×512 | LDL rounding | 198.6 | 173.4 | 254.6 | 1730.8 | 1905.0 | 16113.6 | 4531.9 |
| 4×512 | Full ridge | 218.0 | 178.0 | 255.8 | 1826.6 | 2336.0 | 16113.6 | 4627.7 |
| 4×512 | Rank-128 residual | 208.8 | 183.9 | 257.9 | 1826.6 | 2336.0 | 16113.6 | 4627.7 |
| 4×512 | Two-sided gap projection | 194.7 | 180.4 | 259.9 | 1826.6 | 2336.0 | 16113.6 | 4627.7 |

**Cohort B**

| Shape | Path | Build inputs | Graph | First request | Resident | Build peak | Raw | Adjusted |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1×512 | Original four passes | 0.0 | 0.0 | 1742.1 | 0.0 | 0.0 | 8712.4 | 3186.1 |
| 1×512 | Fused | 1.1 | 327.6 | 114.0 | 442.2 | 488.3 | 8294.9 | 3210.8 |
| 1×512 | Frequency | 36.1 | 254.4 | 113.3 | 506.4 | 552.5 | 8294.9 | 3275.0 |
| 1×512 | Probability mass | 21.7 | 254.7 | 113.5 | 506.4 | 552.5 | 8294.9 | 3275.0 |
| 1×512 | Vocabulary leverage | 22.5 | 239.3 | 113.2 | 506.4 | 552.5 | 8294.9 | 3275.0 |
| 1×512 | Kernel vote | 1.9 | 310.9 | 116.0 | 414.3 | 461.4 | 8294.9 | 3182.9 |
| 1×512 | Prefix kernel ridge | 2.4 | 275.6 | 114.8 | 414.3 | 461.4 | 8294.9 | 3182.9 |
| 1×8192 | Original four passes | 0.0 | 0.0 | 1938.1 | 0.0 | 0.0 | 49514.0 | 9437.8 |
| 1×8192 | Fused | 3.3 | 575.0 | 487.0 | 6174.0 | 6872.1 | 42877.9 | 8975.8 |
| 1×8192 | Frequency | 25.7 | 514.8 | 485.8 | 6270.2 | 6968.2 | 42877.9 | 9072.0 |
| 1×8192 | Probability mass | 28.8 | 510.6 | 489.5 | 6270.2 | 6968.2 | 42877.9 | 9072.0 |
| 1×8192 | Vocabulary leverage | 26.6 | 509.2 | 484.5 | 6270.2 | 6968.2 | 42877.9 | 9072.0 |
| 1×8192 | Kernel vote | 4.6 | 526.1 | 484.0 | 6177.1 | 6876.7 | 42877.9 | 8978.9 |
| 1×8192 | Prefix kernel ridge | 4.2 | 541.6 | 484.1 | 6178.1 | 6877.7 | 42877.9 | 8979.9 |
| 4×512 | Original four passes | 0.0 | 0.0 | 1455.4 | 0.0 | 0.0 | 17308.6 | 4459.2 |
| 4×512 | Fused | 1.5 | 220.1 | 255.2 | 1634.6 | 1808.8 | 15650.3 | 4435.7 |
| 4×512 | Frequency | 21.6 | 183.4 | 251.6 | 1730.8 | 1905.0 | 15650.3 | 4531.9 |
| 4×512 | Probability mass | 21.9 | 183.8 | 257.9 | 1730.8 | 1905.0 | 15650.3 | 4531.9 |
| 4×512 | Vocabulary leverage | 22.2 | 175.4 | 258.2 | 1730.8 | 1905.0 | 15650.3 | 4531.9 |
| 4×512 | Kernel vote | 2.7 | 187.4 | 255.1 | 1642.9 | 1823.0 | 15650.3 | 4444.0 |
| 4×512 | Prefix kernel ridge | 2.6 | 187.4 | 257.5 | 1642.9 | 1823.0 | 15650.3 | 4444.0 |

## How much setup do the warm savings cover?

This sensitivity check adds elapsed time over the actual uninterrupted requests, including both orders. It gives the same request mix to each method and its own Fused reference. The ranking still uses median paired percentages against original Ouro. A slow outlier counts in full here. The last two controls are outside the five-method ranking.

Warm ms saved is the sum of Fused time minus the sum of candidate time. Extra setup is the difference in private construction and graph capture, including their warmups. Net subtracts extra setup once. A negative net means that the measured request total plus this setup was larger. Shared loading and packing cancel. The calculation assumes that the offline products above are already available. It excludes the separate post-build probe. It combines single setup observations with measured warm calls, so it is an illustration of cost scale. Fixed setup order and allocator reuse can bias it.

| Method | Shape | Requests | Warm ms saved | Extra setup ms | Net ms saved |
| :--- | :--- | ---: | ---: | ---: | ---: |
| LDL rounding | 1×512 | 70 | +54.32 | +108.32 | −54.00 |
| LDL rounding | 1×8192 | 42 | +36.15 | +109.31 | −73.16 |
| LDL rounding | 4×512 | 70 | +79.59 | +162.31 | −82.72 |
| Prefix kernel ridge | 1×512 | 70 | −43.56 | −50.69 | +7.13 |
| Prefix kernel ridge | 1×8192 | 42 | −42.32 | −32.52 | −9.80 |
| Prefix kernel ridge | 4×512 | 70 | −161.78 | −31.48 | −130.31 |
| Two-sided gap projection | 1×512 | 70 | −18.02 | +121.06 | −139.08 |
| Two-sided gap projection | 1×8192 | 42 | +30.93 | +129.40 | −98.47 |
| Two-sided gap projection | 4×512 | 70 | −11.26 | +165.45 | −176.71 |
| Rank-128 residual | 1×512 | 70 | +1.18 | +109.03 | −107.85 |
| Rank-128 residual | 1×8192 | 42 | −28.94 | +119.14 | −148.08 |
| Rank-128 residual | 4×512 | 70 | +26.91 | +183.06 | −156.15 |
| Vocabulary leverage | 1×512 | 70 | −165.91 | −66.92 | −98.99 |
| Vocabulary leverage | 1×8192 | 42 | −322.66 | −42.44 | −280.22 |
| Vocabulary leverage | 4×512 | 70 | −623.29 | −23.95 | −599.35 |
| Nearest INT8 | 1×512 | 70 | +69.98 | +140.21 | −70.23 |
| Nearest INT8 | 1×8192 | 42 | +65.86 | +127.80 | −61.93 |
| Nearest INT8 | 4×512 | 70 | +78.20 | +165.74 | −87.54 |
| Frequency | 1×512 | 70 | +25.94 | −38.21 | +64.15 |
| Frequency | 1×8192 | 42 | −34.37 | −37.76 | +3.39 |
| Frequency | 4×512 | 70 | −83.37 | −16.61 | −66.75 |

For example, ordinary INT8 rounding saved time in the warm calls at every shape. In these panels none of the three totals covered the extra setup. Dividing the observed extra setup by the arithmetic mean time saved per request and rounding up gives 141, 82, 149 requests at 1×512, 1×8192 and 4×512, respectively. These illustrative counts assume the same request mix and unchanged rates. They are sensitive to the single startup observations.

## Fallback, failed guesses and reuse

A wrong draft usually triggers a correction inside the verified pipeline. A guard rejection causes a much more expensive fallback. These are different events. The stress tests forced each condition separately and then submitted a clean request. Scratch storage was poisoned before each injected case. All times are observed ranges over five different methods, one validation group per shape, during concurrent quality work. They are diagnostic and neither paired speedup estimates nor typical tail latencies.

| Shape | Forced misses ms | Forced restart ms | Next request ms |
| :--- | ---: | ---: | ---: |
| 1×512 | 247.3–251.9 | 1684.1–1731.6 | 151.1–156.4 |
| 1×8192 | 635.7–643.4 | 2040.7–2105.3 | 465.5–473.2 |
| 4×512 | 316.9–320.9 | 1814.8–1873.7 | 262.2–284.7 |

Each of the 15 forced restarts occurred exactly once. There were no additional fallback events in the miss and resume cases. All returned greedy IDs, the last output vector and live KV matched. The device guard also passed 160 boundary checks. A zero observed natural fallback count is compatible with rare events in deployment. At a different fallback rate, the reported medians may be misleading.

[Detailed build data](Setup.csv) · [Stress data](Stress.csv) · [Scores](Quality.csv) · [Results](Results.md) · [Summary](README.md)
