# Isolated latency measurements

[Main results](README.md) · [One-page scoreboard](SCOREBOARD.pdf) · [Timing CSV](timing.csv) · [Timing protocol](PROTOCOL.md#paired-latency)

H, I and J are the three independent panels on physical H100s 2, 1 and 0 respectively. J repeat uses the same long prompts on GPU 3, with another order seed. Each linked sample file preserves the paired trial order and output digests. The two savings columns compare the **16-coordinate** version with each baseline. Brackets are pointwise 95% resampling intervals on the median paired percentage reduction. Positive values mean less time. A dash means the program did not participate.

## Warm decode

Milliseconds per batched autoregressive step, median of 16 observations. One request generates 32 steps. All four decoder passes and cache maintenance remain inside the step measurement. Prefill is separated by synchronized wall times.

| Panel | Shape | Original ms | Reusable ms | 16-coord ms | Full width ms | vs reusable % | vs original % |
|---|---|---:|---:|---:|---:|---:|---:|
| [H](jobs/a6766603-4cad-4aff-9b45-10050430a69b/samples.json) | 1 × 512 | 43.518 | 6.949 | 6.831 | — | 1.74 [1.36, 2.24] | 84.30 [84.23, 84.40] |
| [H](jobs/a6766603-4cad-4aff-9b45-10050430a69b/samples.json) | 1 × 8192 | 43.303 | 9.838 | 9.738 | — | 1.00 [0.97, 1.08] | 77.49 [77.33, 77.57] |
| [H](jobs/a6766603-4cad-4aff-9b45-10050430a69b/samples.json) | 4 × 512 | 43.503 | 8.944 | 8.869 | — | 0.71 [0.50, 1.04] | 79.62 [79.46, 79.68] |
| [I](jobs/c46e0227-7198-42da-b56b-458f5f25cc59/samples.json) | 1 × 512 | 42.072 | 6.960 | 6.858 | — | 1.54 [1.39, 1.95] | 83.74 [83.68, 83.83] |
| [I](jobs/c46e0227-7198-42da-b56b-458f5f25cc59/samples.json) | 1 × 8192 | 42.742 | 9.869 | 9.751 | — | 1.16 [1.07, 1.23] | 77.19 [77.11, 77.42] |
| [I](jobs/c46e0227-7198-42da-b56b-458f5f25cc59/samples.json) | 4 × 512 | 42.642 | 8.983 | 8.877 | — | 1.22 [0.59, 1.31] | 79.17 [79.03, 79.45] |
| [J](jobs/f84294da-24a1-48ea-967a-c8dfcee7ac34/samples.json) | 1 × 512 | 41.953 | 6.979 | 6.850 | 6.865 | 1.72 [1.58, 1.90] | 83.70 [83.61, 83.80] |
| [J](jobs/f84294da-24a1-48ea-967a-c8dfcee7ac34/samples.json) | 1 × 8192 | 42.230 | 9.870 | 9.737 | 9.765 | 1.35 [1.27, 1.41] | 76.94 [76.83, 77.11] |
| [J](jobs/f84294da-24a1-48ea-967a-c8dfcee7ac34/samples.json) | 4 × 512 | 42.388 | 8.989 | 8.875 | 8.868 | 1.23 [0.99, 1.45] | 79.02 [78.87, 79.17] |
| [J repeat](jobs/cb8d17a9-8131-4291-bd0d-205f4f5a3a7b/samples.json) | 1 × 8192 | 42.698 | 9.897 | 9.766 | 9.777 | 1.38 [1.21, 1.46] | 77.13 [76.93, 77.54] |

## Whole warm requests

Milliseconds per request, median of 10 independent paired trials without an intervening timing hook. One request includes prefix construction, 32 generated steps, fallback if needed and host materialization of the generated IDs.

| Panel | Shape | Original ms | Reusable ms | 16-coord ms | Full width ms | vs reusable % | vs original % |
|---|---|---:|---:|---:|---:|---:|---:|
| [H](jobs/a6766603-4cad-4aff-9b45-10050430a69b/requests.json) | 1 × 512 | 1439.491 | 257.525 | 254.059 | — | 1.63 [0.76, 1.94] | 82.37 [82.25, 82.49] |
| [H](jobs/a6766603-4cad-4aff-9b45-10050430a69b/requests.json) | 1 × 8192 | 1752.719 | 608.361 | 604.881 | — | 0.63 [0.43, 0.70] | 65.53 [65.43, 65.82] |
| [H](jobs/a6766603-4cad-4aff-9b45-10050430a69b/requests.json) | 4 × 512 | 1463.531 | 345.669 | 342.430 | — | 0.85 [0.17, 1.12] | 76.62 [76.44, 76.64] |
| [I](jobs/c46e0227-7198-42da-b56b-458f5f25cc59/requests.json) | 1 × 512 | 1401.237 | 257.178 | 252.969 | — | 1.78 [0.69, 2.40] | 81.96 [81.85, 82.29] |
| [I](jobs/c46e0227-7198-42da-b56b-458f5f25cc59/requests.json) | 1 × 8192 | 1732.358 | 608.672 | 605.067 | — | 0.63 [0.51, 0.77] | 65.12 [64.94, 65.36] |
| [I](jobs/c46e0227-7198-42da-b56b-458f5f25cc59/requests.json) | 4 × 512 | 1434.322 | 345.377 | 343.318 | — | 0.74 [0.37, 0.82] | 76.11 [75.92, 76.26] |
| [J](jobs/f84294da-24a1-48ea-967a-c8dfcee7ac34/requests.json) | 1 × 512 | 1388.301 | 256.235 | 253.303 | 252.993 | 1.21 [0.83, 1.57] | 81.75 [81.65, 81.84] |
| [J](jobs/f84294da-24a1-48ea-967a-c8dfcee7ac34/requests.json) | 1 × 8192 | 1711.000 | 609.176 | 604.990 | 606.028 | 0.72 [0.54, 0.82] | 64.64 [64.54, 64.98] |
| [J](jobs/f84294da-24a1-48ea-967a-c8dfcee7ac34/requests.json) | 4 × 512 | 1430.109 | 345.235 | 341.833 | 342.467 | 0.84 [0.60, 1.36] | 76.05 [75.90, 76.32] |
| [J repeat](jobs/cb8d17a9-8131-4291-bd0d-205f4f5a3a7b/requests.json) | 1 × 8192 | 1759.263 | 609.871 | 605.270 | 605.531 | 0.78 [0.66, 0.89] | 65.63 [65.21, 65.74] |

Each sample spans one whole request. Taking the median after timing the whole call avoids adding unrelated medians. An isolated timing pair uses the same prompt and device but the two programs execute sequentially.

## Does the order change the result?

Across H, I and J, the 16-coordinate decoder finished sooner than the reusable decoder in **143 of 144 paired step measurements** and **88 of 90 paired whole requests**. Both order-specific medians were positive at each workload on each card. Some observations reversed the ranking.

As a sensitivity check, keep each neighboring pair of reversed orders together, resample those two-trial blocks 20,000 times with seed 746 and recompute the median. All nine step and nine whole-request intervals for the complete variant stayed above zero. Only five blocks per shape are available for the whole requests, so the intervals are descriptive. No independence across devices or prompts is assumed. The [order checks](order-checks.csv) include the matched full-width contrasts separately.

## Attribution

Each isolated full-width comparison keeps the current-key bound and separate live stores. It removes the projection-specific key clear and uses all 128 dummy coordinates. The final two columns measure the incremental benefit of switching to the 16-coordinate program under this control.

| Panel | Shape | Full width vs reusable, step % | Projection vs full, step % | Projection vs full, request % |
|---|---|---:|---:|---:|
| J | 1 × 512 | 1.650 [1.334, 1.870] | 0.081 [−0.014, 0.254] | −0.036 [−0.269, 0.213] |
| J | 1 × 8192 | 1.028 [0.989, 1.085] | 0.304 [0.216, 0.374] | 0.183 [0.026, 0.261] |
| J | 4 × 512 | 1.322 [0.971, 1.510] | −0.044 [−0.236, 0.052] | 0.110 [−0.120, 0.285] |
| J repeat | 1 × 8192 | 1.262 [1.177, 1.286] | 0.141 [0.054, 0.196] | −0.008 [−0.108, 0.177] |

The long-context incremental step improvement repeated. The incremental whole-request interval on GPU 3 includes zero. Earlier concurrent validation contrasts produced mixed signs, including at context 8192. The most consistent finding concerns the full set of changes measured against the reusable baseline. [Paired store controls](METHODS.md#how-much-each-change-contributed)

## Peak memory

Maximum allocated GPU MiB over the warm decode trials, adjusted for other resident pools in the process. The model weights and the selected engine's allocated state are included. Whole-request peaks appear in [timing.csv](timing.csv) and the raw allocator peaks are retained in the sample files.

| Panel | Shape | Original | Reusable | 16-coordinate | Full width |
|---|---|---:|---:|---:|---:|
| H | 1 × 512 | 3,190.32 | 3,311.25 | 3,311.37 | — |
| H | 1 × 8192 | 9,468.68 | 9,596.78 | 9,596.79 | — |
| H | 4 × 512 | 4,554.79 | 4,971.20 | 4,971.20 | — |
| I | 1 × 512 | 3,190.32 | 3,311.25 | 3,311.37 | — |
| I | 1 × 8192 | 9,468.68 | 9,596.79 | 9,596.78 | — |
| I | 4 × 512 | 4,554.79 | 4,971.20 | 4,971.20 | — |
| J | 1 × 512 | 3,190.32 | 3,311.25 | 3,311.25 | 3,311.37 |
| J | 1 × 8192 | 9,500.68 | 9,628.79 | 9,628.78 | 9,628.78 |
| J | 4 × 512 | 4,618.79 | 5,035.20 | 5,035.20 | 5,035.20 |
| J repeat | 1 × 8192 | 9,404.56 | 9,532.79 | 9,532.66 | 9,532.66 |

## Fresh-process startup

One engine per fresh Python process on a single isolated device. Four balanced trials per engine and shape, 48 processes total. Request timing starts with verified weights loaded and IDs already on the GPU. It includes creation of the optimized pool, packing, graph capture, prefill, 32 greedy steps and host transfer. The second call uses the same pool. Disk and compiler caches may persist. Single-program peaks include the model. Ranges give the minimum and maximum of the four observed first calls.

| Workload | Engine | First ms | Observed range | Second ms | First peak MiB | Second peak MiB |
|---|---|---:|---:|---:|---:|---:|
| 1 × 512 | Original | 1863.55 | 1802.40–1949.72 | 1506.76 | 3195.5 | 3195.7 |
| 1 × 512 | Reusable | 1141.95 | 1125.83–1159.85 | 256.84 | 3311.4 | 3311.4 |
| 1 × 512 | 16-coordinate | 1139.29 | 1115.45–1151.41 | 252.14 | 3311.4 | 3311.4 |
| 1 × 512 | Full width | 1138.92 | 1112.43–1145.43 | 253.78 | 3311.4 | 3311.4 |
| 1 × 8192 | Original | 2122.13 | 2078.12–2217.13 | 1761.90 | 9404.6 | 9404.6 |
| 1 × 8192 | Reusable | 1479.90 | 1467.84–1497.20 | 608.75 | 9532.8 | 9532.8 |
| 1 × 8192 | 16-coordinate | 1473.74 | 1451.46–1487.06 | 604.11 | 9532.8 | 9532.8 |
| 1 × 8192 | Full width | 1484.37 | 1463.92–1507.09 | 605.03 | 9532.8 | 9532.8 |
| 4 × 512 | Original | 1873.74 | 1778.20–1956.77 | 1542.80 | 4426.7 | 4426.7 |
| 4 × 512 | Reusable | 1215.43 | 1215.17–1224.29 | 345.31 | 4843.2 | 4843.2 |
| 4 × 512 | 16-coordinate | 1210.15 | 1204.03–1241.30 | 341.37 | 4843.2 | 4843.2 |
| 4 × 512 | Full width | 1226.57 | 1204.91–1230.72 | 342.28 | 4843.2 | 4843.2 |

[All fresh-process samples](jobs/c85d1062-c863-447f-9678-0e1d875ee43d/startup.json) · [Startup table with checkpoint loading](startup.csv) · [Process summary](jobs/c85d1062-c863-447f-9678-0e1d875ee43d/result.json)

Each program produced the same IDs both times. All four programs also agreed within each prompt. A shared process makes startup comparisons sensitive to which program pays for initialization. For example, on H the projected program ran first and took 840 ms on its first short call. The reusable program ran next and took 305 ms. In the validation pilot, the reusable program ran first and took 859 ms, with the projected call then taking 306 ms.
