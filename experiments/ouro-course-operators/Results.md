# Paired results on the frozen test panels

Positive means faster in all saving columns. Times are synchronized wall-clock milliseconds. Brackets give pointwise 95% bootstrap intervals. The full request includes prefill, 32 generated tokens per row, verification, any corrections or cache repair, and transferring the final token IDs to the host. A step advances the whole batch. Timings use pretokenized device inputs.

## Ranking by request time saved against original Ouro

Values are percentages saved relative to the named reference, with equal weight on the three workload medians. A candidate can be much faster than original Ouro while adding little to the optimized decoder. Only the comparison with its own control isolates the named numerical choice. The two cohorts have separately timed originals. The rank is descriptive, especially for overlapping intervals.

| Rank | Numerical method | Matched control | vs original % | vs control % | vs Fused % |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 1 | LDL rounding | Nearest INT8 | 82.908 [82.749, 83.241] | −0.053 [−0.184, 0.069] | 0.371 [0.293, 0.472] |
| 2 | Prefix kernel ridge | Kernel vote | 82.888 [82.647, 83.185] | 0.136 [−0.205, 0.599] | −0.377 [−0.850, −0.147] |
| 3 | Two-sided gap projection | Rank-128 residual | 82.859 [82.660, 83.113] | −0.071 [−0.288, 0.081] | −0.114 [−0.251, 0.049] |
| 4 | Rank-128 residual | Full ridge | 82.857 [82.671, 83.087] | 0.163 [−0.090, 0.342] | −0.069 [−0.189, 0.073] |
| 5 | Vocabulary leverage | Probability mass | 82.571 [82.333, 82.844] | 0.141 [−0.029, 0.275] | −1.478 [−2.711, −0.912] |

See the [workload comparison chart](figs/request-savings.pdf) for paired uncertainty and [Five-methods.csv](Five-methods.csv) for the numerical source.

## Absolute times and paired effects

The original and own-control times in each row are the medians in the same seven-arm comparison. Paired percentage changes use the median of individual ratios. A ratio computed from the displayed medians can differ. The full [contrast table](Five-methods.csv) adds absolute paired differences in ms, speed ratios, sensitivity intervals and win counts.

### Full request

| Idea | Shape | Idea ms | Original ms | Control ms | vs original % | vs control % | vs Fused % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LDL rounding | 1×512 | 129.944 | 1453.228 | 128.917 | 91.113 [90.903, 91.334] | −0.007 [−0.286, 0.113] | 0.545 [0.390, 0.689] |
| LDL rounding | 1×8192 | 456.498 | 1763.590 | 455.782 | 74.106 [73.801, 74.793] | −0.099 [−0.287, 0.029] | 0.145 [0.040, 0.298] |
| LDL rounding | 4×512 | 247.320 | 1484.783 | 247.408 | 83.505 [83.162, 83.905] | −0.054 [−0.239, 0.250] | 0.422 [0.278, 0.578] |
| Prefix kernel ridge | 1×512 | 131.180 | 1432.462 | 130.803 | 90.798 [90.566, 91.124] | 0.407 [−0.391, 1.519] | −0.146 [−1.229, 0.374] |
| Prefix kernel ridge | 1×8192 | 459.053 | 1804.103 | 459.608 | 74.691 [74.069, 75.623] | 0.400 [−0.077, 0.784] | −0.243 [−0.724, 0.359] |
| Prefix kernel ridge | 4×512 | 249.547 | 1476.383 | 248.069 | 83.176 [82.915, 83.371] | −0.398 [−0.856, 0.622] | −0.742 [−1.573, −0.482] |
| Two-sided gap projection | 1×512 | 130.946 | 1453.228 | 130.396 | 91.013 [90.791, 91.208] | −0.142 [−0.326, 0.152] | −0.056 [−0.335, 0.159] |
| Two-sided gap projection | 1×8192 | 457.525 | 1763.590 | 458.627 | 74.112 [73.695, 74.617] | 0.102 [−0.027, 0.287] | −0.080 [−0.191, 0.271] |
| Two-sided gap projection | 4×512 | 247.842 | 1484.783 | 246.557 | 83.453 [83.099, 83.698] | −0.174 [−0.683, 0.100] | −0.206 [−0.456, 0.085] |
| Rank-128 residual | 1×512 | 130.396 | 1453.228 | 131.375 | 91.010 [90.830, 91.283] | 0.162 [−0.114, 0.514] | −0.067 [−0.214, 0.043] |
| Rank-128 residual | 1×8192 | 458.627 | 1763.590 | 457.358 | 74.097 [73.715, 74.619] | −0.189 [−0.401, 0.066] | −0.168 [−0.286, 0.016] |
| Rank-128 residual | 4×512 | 246.557 | 1484.783 | 248.744 | 83.463 [83.100, 83.746] | 0.516 [−0.138, 0.836] | 0.027 [−0.278, 0.406] |
| Vocabulary leverage | 1×512 | 133.039 | 1432.462 | 133.770 | 90.741 [90.422, 91.101] | 0.237 [−0.175, 0.509] | −0.446 [−3.178, 0.653] |
| Vocabulary leverage | 1×8192 | 460.411 | 1804.103 | 462.420 | 74.335 [73.710, 74.816] | 0.177 [−0.071, 0.326] | −0.461 [−2.890, 0.157] |
| Vocabulary leverage | 4×512 | 255.833 | 1476.383 | 255.298 | 82.636 [82.445, 83.049] | 0.009 [−0.160, 0.354] | −3.529 [−4.427, −2.749] |

### Decode step

| Idea | Shape | Idea ms | Original ms | Control ms | vs original % | vs control % | vs Fused % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LDL rounding | 1×512 | 3.582 | 44.195 | 3.532 | 92.032 [91.812, 92.302] | −0.340 [−0.534, −0.048] | 0.812 [0.456, 1.056] |
| LDL rounding | 1×8192 | 6.563 | 43.596 | 6.561 | 84.903 [84.746, 85.590] | −0.011 [−0.065, 0.050] | 0.435 [0.390, 0.482] |
| LDL rounding | 4×512 | 6.451 | 44.140 | 6.457 | 85.534 [85.146, 85.934] | 0.017 [−0.199, 0.271] | 0.674 [0.283, 0.920] |
| Prefix kernel ridge | 1×512 | 3.605 | 43.930 | 3.603 | 91.934 [91.616, 92.243] | 0.588 [−0.267, 1.597] | 0.001 [−1.492, 0.972] |
| Prefix kernel ridge | 1×8192 | 6.565 | 43.884 | 6.573 | 85.011 [84.386, 85.726] | 0.300 [−0.127, 1.580] | 0.910 [−0.189, 1.118] |
| Prefix kernel ridge | 4×512 | 6.516 | 43.442 | 6.480 | 85.190 [84.704, 85.421] | 0.026 [−0.537, 0.774] | −0.635 [−1.710, −0.340] |
| Two-sided gap projection | 1×512 | 3.606 | 44.195 | 3.596 | 91.922 [91.697, 92.180] | 0.078 [−0.178, 0.341] | −0.099 [−0.459, 0.198] |
| Two-sided gap projection | 1×8192 | 6.584 | 43.596 | 6.596 | 84.808 [84.505, 85.528] | 0.122 [−0.001, 0.191] | 0.047 [−0.011, 0.148] |
| Two-sided gap projection | 4×512 | 6.464 | 44.140 | 6.443 | 85.417 [85.178, 85.742] | −0.083 [−0.670, 0.258] | −0.116 [−0.604, 0.245] |
| Rank-128 residual | 1×512 | 3.596 | 44.195 | 3.603 | 92.007 [91.723, 92.228] | 0.002 [−0.241, 0.170] | −0.090 [−0.392, 0.155] |
| Rank-128 residual | 1×8192 | 6.596 | 43.596 | 6.590 | 84.804 [84.622, 85.511] | −0.023 [−0.088, 0.049] | −0.024 [−0.119, 0.032] |
| Rank-128 residual | 4×512 | 6.443 | 44.140 | 6.492 | 85.430 [85.224, 85.712] | 0.680 [−0.066, 0.832] | 0.007 [−0.368, 0.360] |
| Vocabulary leverage | 1×512 | 3.671 | 43.930 | 3.695 | 91.724 [91.316, 92.010] | −0.046 [−0.152, 0.341] | −1.198 [−3.593, 0.389] |
| Vocabulary leverage | 1×8192 | 6.671 | 43.884 | 6.780 | 84.678 [83.305, 85.276] | −0.080 [−0.135, −0.015] | −0.899 [−5.675, 0.321] |
| Vocabulary leverage | 4×512 | 6.721 | 43.442 | 6.717 | 84.581 [84.324, 84.928] | 0.033 [−0.281, 0.509] | −4.412 [−5.288, −2.838] |

## What changed when the numerical ingredient was enabled?

The table uses once-per-group counts from the uninterrupted requests. Both repeated orders must report identical work. For singletons the main count is complete stack sweeps. For batches it is row-restoration events. The second count is speculative revisions. Every pair reads candidate / control. No comparison crosses cohorts. A smaller count does not guarantee a shorter request.

| Method | Shape | Counter | Events | Revisions | Both unchanged | Saving in unchanged groups % |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| LDL rounding | 1×512 | waves | 2099 / 2095 | 710 / 710 | 25 / 35 | 0.072 |
| LDL rounding | 1×8192 | waves | 1189 / 1185 | 376 / 371 | 17 / 21 | −0.046 |
| LDL rounding | 4×512 | restores | 64 / 67 | 549 / 543 | 19 / 35 | −0.126 |
| Prefix kernel ridge | 1×512 | waves | 2091 / 2108 | 704 / 735 | 4 / 35 | −0.272 |
| Prefix kernel ridge | 1×8192 | waves | 1174 / 1179 | 365 / 374 | 3 / 21 | 0.193 |
| Prefix kernel ridge | 4×512 | restores | 65 / 52 | 552 / 544 | 7 / 35 | −0.434 |
| Two-sided gap projection | 1×512 | waves | 2100 / 2095 | 715 / 711 | 25 / 35 | −0.112 |
| Two-sided gap projection | 1×8192 | waves | 1181 / 1190 | 370 / 376 | 16 / 21 | 0.013 |
| Two-sided gap projection | 4×512 | restores | 66 / 63 | 551 / 550 | 11 / 35 | −0.683 |
| Rank-128 residual | 1×512 | waves | 2095 / 2100 | 711 / 716 | 25 / 35 | 0.087 |
| Rank-128 residual | 1×8192 | waves | 1190 / 1182 | 376 / 371 | 17 / 21 | −0.106 |
| Rank-128 residual | 4×512 | restores | 63 / 67 | 550 / 540 | 8 / 35 | 0.709 |
| Vocabulary leverage | 1×512 | waves | 2168 / 2183 | 767 / 775 | 26 / 35 | 0.096 |
| Vocabulary leverage | 1×8192 | waves | 1255 / 1261 | 428 / 433 | 16 / 21 | 0.126 |
| Vocabulary leverage | 4×512 | restores | 90 / 86 | 584 / 582 | 19 / 35 | −0.026 |

The final column conditions on observed work and is exploratory. Identical counts can hide different branches or memory access. It cannot identify a causal kernel effect.

## Sensitivity to ordering, group dependence and multiple comparisons

For each method and shape, the second column of estimates uses the average of each arm’s two timings within a group before taking a median of paired percentages. The primary analysis retains both opposite-order observations. The omitted-article range drops every group touching the same article, then repeats over articles. The last interval uses 50,000 resamples and Bonferroni tail probabilities for 15 method-by-workload comparisons. The step, control, Fused and original families are considered separately.

| Method | Shape | vs control % | Balanced % | Omit one article % | Adjusted interval % | Evidence |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| LDL rounding | 1×512 | −0.007 | −0.011 | −0.060 to −0.003 | [−0.781, 0.199] | uncertain |
| LDL rounding | 1×8192 | −0.099 | −0.038 | −0.161 to −0.031 | [−0.392, 0.135] | uncertain |
| LDL rounding | 4×512 | −0.054 | +0.056 | −0.087 to +0.032 | [−0.375, 0.339] | uncertain |
| Prefix kernel ridge | 1×512 | +0.407 | +0.168 | −0.174 to +0.713 | [−0.621, 1.943] | uncertain |
| Prefix kernel ridge | 1×8192 | +0.400 | +0.316 | +0.291 to +0.472 | [−0.157, 0.888] | uncertain |
| Prefix kernel ridge | 4×512 | −0.398 | −0.273 | −0.682 to −0.216 | [−0.924, 1.031] | uncertain |
| Two-sided gap projection | 1×512 | −0.142 | −0.039 | −0.242 to −0.126 | [−0.439, 0.267] | uncertain |
| Two-sided gap projection | 1×8192 | +0.102 | +0.099 | +0.036 to +0.198 | [−0.100, 0.517] | uncertain |
| Two-sided gap projection | 4×512 | −0.174 | −0.356 | −0.486 to −0.056 | [−0.796, 0.281] | uncertain |
| Rank-128 residual | 1×512 | +0.162 | +0.174 | −0.075 to +0.395 | [−0.295, 0.603] | uncertain |
| Rank-128 residual | 1×8192 | −0.189 | −0.216 | −0.206 to −0.106 | [−0.527, 0.162] | uncertain |
| Rank-128 residual | 4×512 | +0.516 | +0.569 | +0.142 to +0.557 | [−0.200, 0.999] | uncertain |
| Vocabulary leverage | 1×512 | +0.237 | +0.236 | −0.337 to +0.352 | [−0.360, 0.678] | uncertain |
| Vocabulary leverage | 1×8192 | +0.177 | +0.075 | +0.126 to +0.217 | [−0.128, 0.408] | uncertain |
| Vocabulary leverage | 4×512 | +0.009 | −0.015 | −0.077 to +0.058 | [−0.502, 0.622] | uncertain |

For each method the following shape sensitivity drops one workload at a time. The family intervals below use five comparisons of equally weighted means. They are approximate and conditional on this host and these prompt populations. See [Ranking.csv](Ranking.csv) for the corresponding statistics on both endpoints.

| Method | Original if a shape is omitted % | Own control if omitted % | Own control adjusted mean interval % |
| :--- | ---: | ---: | ---: |
| LDL rounding | 78.806 to 87.309 | −0.076 to −0.030 | [−0.243, 0.098] |
| Prefix kernel ridge | 78.934 to 86.987 | 0.001 to 0.403 | [−0.313, 0.763] |
| Two-sided gap projection | 78.783 to 87.233 | −0.158 to −0.020 | [−0.322, 0.138] |
| Rank-128 residual | 78.780 to 87.236 | −0.014 to 0.339 | [−0.148, 0.399] |
| Vocabulary leverage | 78.486 to 86.689 | 0.093 to 0.207 | [−0.093, 0.343] |

### How concentrated are the prompts?

The 196 rows have distinct offsets in one shuffled test stream from 57 articles. The short singleton panel draws 35 windows from only three articles, one of which touches 18 groups. Its bootstrap reflects prompt-group variation conditional on this selection. It cannot characterize the uncertainty of deployment on new articles. [Coverage](Panel-coverage.csv) · [All 57 omission analyses](Article-sensitivity.csv)

| Method | Mean vs original if one article omitted % | Mean vs own control if omitted % |
| :--- | ---: | ---: |
| LDL rounding | 82.870 to 83.011 | −0.074 to −0.024 |
| Prefix kernel ridge | 82.826 to 82.936 | −0.057 to 0.239 |
| Two-sided gap projection | 82.804 to 82.927 | −0.175 to −0.032 |
| Rank-128 residual | 82.793 to 82.939 | 0.038 to 0.240 |
| Vocabulary leverage | 82.515 to 82.660 | −0.067 to 0.179 |

## Do the simple implementation choices survive extra checks?

The two simpler draft choices, nearest INT8 and a frequency-ranked half vocabulary, were planned controls. The following sensitivity analysis is exploratory. Each comparison is against Fused in its own timing run. The adjusted intervals cover the two choices at three workloads separately for request and step times. The control programs do not enter the ranking of five. [Control diagnostics](Controls.csv)

| Control | Shape | Request saving % | Adjusted interval % | Omit one article % | Step saving % |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Nearest INT8 | 1×512 | 0.691 [0.446, 0.962] | [0.394, 1.169] | 0.549 to 0.772 | 1.122 [0.662, 1.447] |
| Nearest INT8 | 1×8192 | 0.348 [0.238, 0.461] | [0.193, 0.499] | 0.283 to 0.390 | 0.452 [0.419, 0.505] |
| Nearest INT8 | 4×512 | 0.459 [0.229, 0.668] | [0.158, 0.766] | 0.433 to 0.475 | 0.710 [0.351, 0.901] |
| Frequency | 1×512 | 0.644 [0.456, 0.863] | [0.280, 0.973] | 0.522 to 0.760 | 0.652 [0.337, 0.892] |
| Frequency | 1×8192 | −0.069 [−0.345, 0.323] | [−0.742, 0.450] | −0.148 to 0.079 | 0.299 [−0.890, 0.412] |
| Frequency | 4×512 | 0.135 [−0.881, 0.456] | [−1.067, 0.520] | −0.058 to 0.260 | 0.114 [−1.008, 0.583] |

### Does leverage improve on simply picking frequent tokens?

The primary control changes only how the probability matrix is reduced. Frequency ranking avoids that matrix entirely. The following paired comparison checks whether the spectral method beats this cheaper candidate at the same row budget.

| Workload | Leverage vs frequency, request % | Leverage vs frequency, step % |
| :--- | ---: | ---: |
| 1×512 | −0.890 [−3.398, −0.163] | −0.936 [−3.841, −0.075] |
| 1×8192 | −0.341 [−2.133, −0.125] | −0.271 [−4.812, −0.018] |
| 4×512 | −3.165 [−4.078, −1.665] | −3.528 [−5.219, −1.687] |

## All controls and measured paths

The split endpoint is measured separately. Its prefill median plus 32 times the step median need not equal the median uninterrupted request. The p95 is descriptive and uses 70, 42 or 70 requests for the corresponding workload. All timing samples and fallback counters were retained.

### [A · LDL and rank methods](evidence/31a9d6a8-8c85-425e-aa6f-cfe0b3665041/result.json)

**1×512**

| Path | Request ms | p95 ms | Step ms | Split prefill ms | vs original % | vs Fused % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original four passes | 1453.23 | 1505.32 | 44.195 | 44.40 | 0.000 | −1017.035 |
| Fused | 130.59 | 153.76 | 3.593 | 15.65 | 91.048 | 0.000 |
| Nearest INT8 | 128.92 | 151.74 | 3.532 | 15.60 | 91.071 | 0.691 |
| LDL rounding | 129.94 | 152.69 | 3.582 | 15.65 | 91.113 | 0.545 |
| Full ridge | 131.37 | 152.49 | 3.603 | 15.62 | 90.997 | −0.247 |
| Rank-128 residual | 130.40 | 154.72 | 3.596 | 15.66 | 91.010 | −0.067 |
| Two-sided gap projection | 130.95 | 152.77 | 3.606 | 15.66 | 91.013 | −0.056 |

**1×8192**

| Path | Request ms | p95 ms | Step ms | Split prefill ms | vs original % | vs Fused % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original four passes | 1763.59 | 1815.64 | 43.596 | 373.11 | 0.000 | −285.866 |
| Fused | 457.83 | 485.05 | 6.591 | 246.10 | 74.084 | 0.000 |
| Nearest INT8 | 455.78 | 483.39 | 6.561 | 246.62 | 74.155 | 0.348 |
| LDL rounding | 456.50 | 486.40 | 6.563 | 246.81 | 74.106 | 0.145 |
| Full ridge | 457.36 | 479.72 | 6.590 | 246.67 | 74.117 | 0.056 |
| Rank-128 residual | 458.63 | 486.83 | 6.596 | 246.40 | 74.097 | −0.168 |
| Two-sided gap projection | 457.52 | 478.39 | 6.584 | 246.57 | 74.112 | −0.080 |

**4×512**

| Path | Request ms | p95 ms | Step ms | Split prefill ms | vs original % | vs Fused % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original four passes | 1484.78 | 1552.71 | 44.140 | 77.09 | 0.000 | −505.066 |
| Fused | 248.63 | 266.38 | 6.520 | 40.77 | 83.473 | 0.000 |
| Nearest INT8 | 247.41 | 266.34 | 6.457 | 40.83 | 83.577 | 0.459 |
| LDL rounding | 247.32 | 265.79 | 6.451 | 40.71 | 83.505 | 0.422 |
| Full ridge | 248.74 | 268.42 | 6.492 | 40.85 | 83.424 | −0.285 |
| Rank-128 residual | 246.56 | 267.64 | 6.443 | 40.76 | 83.463 | 0.027 |
| Two-sided gap projection | 247.84 | 268.51 | 6.464 | 40.85 | 83.453 | −0.206 |

### [B · Vocabulary and prefix methods](evidence/12bd6fbe-fdd3-4ed1-8d9b-2d6e0b35c99c/result.json)

**1×512**

| Path | Request ms | p95 ms | Step ms | Split prefill ms | vs original % | vs Fused % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original four passes | 1432.46 | 1464.38 | 43.930 | 44.29 | 0.000 | −1007.110 |
| Fused | 130.48 | 153.98 | 3.599 | 15.66 | 90.967 | 0.000 |
| Frequency | 128.47 | 154.18 | 3.535 | 15.61 | 91.001 | 0.644 |
| Probability mass | 133.77 | 159.98 | 3.695 | 15.66 | 90.717 | −2.544 |
| Vocabulary leverage | 133.04 | 155.52 | 3.671 | 15.63 | 90.741 | −0.446 |
| Kernel vote | 130.80 | 157.81 | 3.603 | 15.82 | 90.844 | −1.009 |
| Prefix kernel ridge | 131.18 | 150.75 | 3.605 | 15.91 | 90.798 | −0.146 |

**1×8192**

| Path | Request ms | p95 ms | Step ms | Split prefill ms | vs original % | vs Fused % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original four passes | 1804.10 | 1918.02 | 43.884 | 373.33 | 0.000 | −293.439 |
| Fused | 457.83 | 484.73 | 6.586 | 246.37 | 74.583 | 0.000 |
| Frequency | 458.16 | 484.22 | 6.672 | 246.71 | 74.651 | −0.069 |
| Probability mass | 462.42 | 497.38 | 6.780 | 246.68 | 74.302 | −0.973 |
| Vocabulary leverage | 460.41 | 495.65 | 6.671 | 246.82 | 74.335 | −0.461 |
| Kernel vote | 459.61 | 477.46 | 6.573 | 249.13 | 74.466 | −0.623 |
| Prefix kernel ridge | 459.05 | 482.00 | 6.565 | 249.08 | 74.691 | −0.243 |

**4×512**

| Path | Request ms | p95 ms | Step ms | Split prefill ms | vs original % | vs Fused % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original four passes | 1476.38 | 1530.97 | 43.442 | 77.42 | 0.000 | −498.769 |
| Fused | 248.32 | 265.91 | 6.496 | 40.76 | 83.299 | 0.000 |
| Frequency | 246.80 | 276.40 | 6.439 | 40.79 | 83.365 | 0.135 |
| Probability mass | 255.30 | 284.52 | 6.717 | 40.80 | 82.684 | −3.609 |
| Vocabulary leverage | 255.83 | 281.74 | 6.721 | 40.84 | 82.636 | −3.529 |
| Kernel vote | 248.07 | 269.66 | 6.480 | 41.12 | 83.203 | −0.935 |
| Prefix kernel ridge | 249.55 | 269.55 | 6.516 | 41.30 | 83.176 | −0.742 |

## Scores and fallback

Each of the eleven alternative paths was compared to the same unmodified original. Label prediction uses 32 shifted next-token targets per row. Greedy continuations advance on each method’s own choices. Counting both tracks or multiplying by implementations would inflate the score denominator.

| Workload | Groups | Scored | Correct | Accuracy % | Perplexity | Mean NLL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1×512 | 35 | 1120 | 567 | 50.6250 | 11.13823 | 2.410383 |
| 1×8192 | 21 | 672 | 384 | 57.1429 | 8.05997 | 2.086910 |
| 4×512 | 35 | 4480 | 2404 | 53.6607 | 8.35729 | 2.123135 |
| All | 91 | 6272 | 3355 | 53.4917 | 8.76308 | 2.170548 |

All tested alternatives had identical scores and 100% agreement with the original on both tracks. On each track and for each alternative the audit checked 308,281,344 logits promoted exactly to FP32 and 105,344,139,264 live BF16 cache words. No bit differences were recorded. These comparisons describe these specific prompts, software and hardware. They are not a universal proof.

All 15 forced restarts, 15 forced-miss requests and 15 recovery requests produced the same returned IDs, last logit vector and live cache as original Ouro. These tests are separate from the primary natural fallback rate. [Stress cases](Stress.csv) · [Every path](Quality.csv) · [Timing replays](Timing-audits.csv)

[Summary](README.md) · [Cold costs and memory](Costs.md) · [Methods](Mathematics.md) · [Reproduction](Reproduce.md)
