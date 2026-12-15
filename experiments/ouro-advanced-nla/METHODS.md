# How the experiments work

[Overview](README.md) · [One-page scoreboard](SCOREBOARD.pdf) · [Measurement ledger](experiments.csv) · [Recompute](verify.py)

## What counts as a win

The primary baseline is the [published reusable decoder](../ouro-nla/METHODS.md#method-1). The reference for quality is the original four-pass Ouro-1.4B checkpoint. Its forward call uses BF16, SDPA, real KV caches, exit index 3, no adaptive exit, no weighted exit and last-token logits. Each program computes four loops of 24 layers per token unless explicitly labeled a diagnostic. In timing, the native path executes those forward calls in a fixed-length greedy loop. The comparison excludes tokenization and network serving.

An improvement needs the same perplexity, accuracy and top-token predictions on the same labels, plus generation with identical greedy tokens. For the finalists we also compare the full vocabulary and the active keys and values. Equal top-token accuracy alone can hide a distribution shift.

The base is `f2e1c3dc66b68dfcb924d7417e7110484bde9d648af48a728b1ebbb1eea94942`. The six files of the reusable decoder match the archived implementation by SHA-256. The [input manifest](inputs.json) pins the model, tokenizer, three raw WikiText-2 splits, decoder and reused evidence. The [measurement ledger](experiments.csv) gives each hypothesis, cheapest rejection test, control IDs, data split, hardware index, implementation hash and reason for a repeat. The earlier [129-run ledger](../ouro-nla/experiments.csv) and 20,111 historical pilot configurations were treated as prior evidence. The initial paired smoke check reproduced eight generated IDs, the active cache and the previous 2,048-label validation scores. [Control](jobs/0144d17e-d4d0-4830-9143-7354fee1b406/result.json)

## The change that reached generation

An optimized decoder replays a CUDA graph over a fixed tile. Live rows hold real keys and values. Future positions in the last tile must contribute zero probability. The earlier decoder already used a negatively scaled copy of the query for those unused keys, checked against the first key. That technique and the original graph speedup predate this study.

Let **q** be the 128-dimensional rotated query and **k** its matching **current** key. The current row is valid for causal attention. Its score gives a lower bound on the largest live score. For an orthogonal coordinate projector **P**, use a dummy key **g** = −2³⁰ **Pq**. Then **q**ᵀ**g** = −2³⁰ ‖**Pq**‖². Even a small projection can separate all unused rows if the retained energy is sufficient. The first 16 coordinates form the projected version. Taking the identity gives the full-width control.

The check forms the following conservative estimate, scaled as in attention.

$$
L=\frac{q^\top(k-g)-2^{-15}\sum_i |q_i| (|k_i|+|g_i|)}{\sqrt{128}}.
$$

The guard requires finite L greater than 256 for each head, layer, pass and step. The numerical margin is a precaution specific to the tested BF16 inputs and FP32 accumulation. The experiment establishes equality on the recorded hardware and data. A different SDPA backend, tile, dtype, model or reduction order needs its own check.

```text
At the start of a request
    Ensure graph coverage for every touched 128-position tile.
    Clear unused values. For the projected path also clear future keys once.
    Fill real prefix rows using native attention strides.
At every head and step
    Apply rotary products in the same BF16 rounding order.
    Store the current real key and value separately.
    Use the current real key to compute L.
    Write the first 16 or all 128 dummy coordinates to later rows in this tile.
    Run dense attention over the fixed storage. Preserve every live operand.
    Accumulate any failed guard in the tile rejection flag.
At a tile boundary
    If the flag was set, discard provisional outputs and replay with native caching.
    Otherwise return only the generated positions and the live cache prefix.
```

The projection narrows **writes to unused positions**. It leaves the live KV cache, all attention contractions, the full vocabulary head and every pass in place. The storage allocation stays essentially the same size. The safety checks, real-row stores, suffix clear, tile transition, greedy selection, output transfer and any replay all run inside the measurement. The frozen implementation digest is in [inputs.json](inputs.json).

### How much each change contributed

The validation comparison uses 14 paired, interleaved calls per workload. Positive percentages indicate lower decode latency. Brackets give 95% resampling intervals on the paired median. The rows have different denominators. Read them individually.

| Increment | 1 × 512 | 1 × 8192 | 4 × 512 |
|---|---:|---:|---:|
| Separate live and future stores, first key retained | 0.953 [0.780, 1.128] | 0.567 [0.495, 0.656] | 0.755 [0.566, 0.997] |
| Current key instead of first, full width | 0.653 [0.501, 0.765] | 0.478 [0.439, 0.534] | 0.495 [0.278, 0.617] |
| 16 instead of 128, current key retained | 0.122 [−0.101, 0.384] | −0.005 [−0.051, 0.075] | −0.085 [−0.301, −0.030] |

The first contrast includes the compiled kernel changes that accompany splitting the store. A separate three-way comparison and a five-way comparison measure the incremental width effect. The isolated four-way comparison also includes native four-pass Ouro. [Three-way](jobs/2bed7965-6aef-4a67-975e-d478d946ce5c/result.json) · [Five-way](jobs/de17c372-3fb5-43c1-956f-53d6b7067c74/result.json) · [Control quality](jobs/b6fa60d7-fac0-443e-9426-f2cd496ae03a/result.json) · [Isolated comparison](jobs/f84294da-24a1-48ea-967a-c8dfcee7ac34/result.json)

### Related execution tests

| Test | Cost targeted | What happened |
|---|---|---|
| [Projection screen](jobs/e0b543eb-a7ab-45f8-a00a-548f68e1c55f/result.json) | Unused coordinates | The 16- and 128-coordinate tests both matched the packed SDPA outputs on 1,024 query-head positions. |
| [Current key](jobs/cbc0327e-c1ed-4a2c-873e-994dc7a3959c/result.json) | Separate first-key fetch | Full width saved 1.34 / 0.90 / 1.14% in validation. |
| [Projected key](jobs/5627b11f-a586-4ee4-903f-4f9433e5f488/result.json) | 112 of 128 inactive coordinates | Saved 1.93 / 1.12 / 1.37% in validation. Chosen before the fresh article checks. |
| [Reuse an old projection](jobs/2ff2a57d-a097-4c7c-8294-3bf588d4f6a8/result.json) | Repeat suffix writes | Recheck the previous dummy with the new query. Saved 1.45 / 0.88 / 0.62%. |
| [One reduction](jobs/6b02604c-ba73-4ca5-b2bd-49e870f1de63/result.json) | Second reduction in the safety check | Saved 1.86 / 1.14 / 0.89%. Only the short generation checks apply. |
| [One warp, eight coordinates](jobs/77ca2807-0dfd-41d7-ade8-c97354f3706a/result.json) | Cross-warp communication | Saved 1.12 / 1.03 / 1.13%. Only the short generation checks apply. |
| [128 generated steps](jobs/d45e7a3e-5e30-4276-8665-5283ec12391b/result.json) | Check whether savings last through the full tile | Saved 1.36 / 1.12 / 1.21%, with 3,072 matching warm IDs. |
| [Fallback and stale state](jobs/7d6c5eb9-761e-4990-a995-e3e6864fe2bf/result.json) | Verify reuse across calls | 18 ordinary or forced cases across two engines, 1,048 matching IDs, six forced replays, no unintended replays. |

Workload order throughout is 1 × 512, 1 × 8192 and 4 × 512. The 32-step validation trials use six paired repetitions per workload, the 128-step trial four. Validation can share a host with jobs on other cards. The three early candidates each matched [384 teacher-forced predictions](jobs/ac629fa6-ed3a-4d3f-981a-5297ceccd5e4/result.json). The one-reduction and one-warp variants were never promoted to finalists.

## Four original numerical questions

### 1. Does a common transition operator predict the fourth update?

A short block Krylov sequence helps only if successive updates are governed by sufficiently similar dynamics and its basis contains the needed directions. The fit reuses 16,384 tokens from 256 calibration articles. Validation has 2,048 tokens from 32 other articles. Define the update at pass i by subtracting consecutive normalized pass boundaries. An operator learned from updates 2→3 and 3→4 acts in a 256-dimensional space fitted from the earlier updates. A 16-column start block and three further blocks, each reorthogonalized twice and factored by QR, yield 64 directions.

First project the true fourth update into each basis. These ideal coefficients are unavailable online. Then fit ridge readouts from update 3 only, with regularization chosen by calibration generalized cross-validation. The ordinary SVD and direct reduced-rank regression (RRR) controls have the same calibration set, dimension and online factor cost. Each predictor uses 262,144 multiply-accumulates per token plus bias and residual arithmetic, with no additional forward or Jacobian-vector product. The fit took 0.469 s. This duration describes fitting.

| Basis or control | Ideal centered energy | Predicted centered energy | PPL | Accuracy | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| Original four passes | — | — | 8.4563 | 53.955% | 100% |
| Plain three passes | — | — | 8.9545 | 53.857% | 92.529% |
| Block Arnoldi | 20.01% | 4.03% | 8.9094 | 53.662% | 92.334% |
| SVD | 23.01% | 4.85% | 8.8970 | 53.564% | 91.992% |
| RRR | 21.28% | 5.18% | 8.8922 | 53.564% | 92.041% |

The shared operator's relative centered squared error on transition 3→4 was 1.019. A dedicated operator reached 0.913. Even the ideal Krylov coefficients gave PPL 8.7753. The deployable Krylov predictor increased mean NLL by 0.0522 nats per target, with a paired article interval of [0.0358, 0.0684]. The evidence ruled out replacing pass four at this cost. No decoder speedup is assigned. [Fit and projections](jobs/981aabdb-75f0-43b6-97c4-b15812add47b/result.json) · [All oracle, control and predictor scores](prediction-screens.csv)

### 2. Can 64 representative KV rows replace a long context?

A useful interpolative decomposition (ID) must preserve the output after softmax. We evaluated 32 streams, each with 32 real causal query steps at context 8192. The streams cover eight fixed pass, layer and head combinations on four sequences. For QR with column pivoting on the transposed historical keys, 56 pivots and eight recent rows form the live-row budget. The uniform control maintains a reservoir plus the same recent ring. The recent control uses its whole budget as a ring.

For ID, write the key and value approximations as T times their representative rows. Apply T to the representative scores **before** softmax and its transpose to the probabilities before combining values. Estimate each aged-out row with a cached least-squares map. This requires extra coefficient reads, which we measured separately from the KV budget.

| Method | Median relative output error | Selection for 32 streams | Update and output per step |
|---|---:|---:|---:|
| Dense optimized attention | 0.17% | 0 ms | 0.0661 ms |
| Recent | 383.19% | 0 ms | 0.0337 ms |
| Uniform | 439.12% | 1.26 ms | 0.0396 ms |
| Pivoted QR | 444.94% | 1,613.86 ms | 0.0343 ms |
| Weighted pivots | 406.48% | 1,616.84 ms | 0.1266 ms |
| ID | 83.49% | 1,777.60 ms | 0.1155 ms |

The reference is the FP32 causal output on the BF16-derived inputs. Relative error can exceed 100% when the true output has small norm. Among 240 rare queries, 144 placed at least half the exact attention mass on one row. The ID error there was 99.18% at the median. Rare means the input appeared at most twice in the first 32,896 calibration tokens. Two coefficient contractions read another 3,673,824 logical bytes per head-step in the measured ID formulation. The cheap pivot-only variants failed the output test. [Timing, setup, maintenance and rare cases](jobs/ea6f24c6-5ec2-44e1-b39c-de5bae2592ff/result.json)

### 3. Can polynomial attention avoid reading all past keys?

The calibrated interval spans pooled score quantiles 0.0005 through 0.9995 with 5% padding on each side. Truncated Chebyshev expansions approximate the shifted exponential. The degree test requires p95 relative error at most 1% in each nonempty calibration slice, with no invalid or materially negative rows. Degree 32 was selected for the raw exponential.

| Context | Calibration interval | Validation scores outside | Queries with any outside | Raw p95 relative error | Clipped dense polynomial / optimized attention |
|---|---|---:|---:|---:|---:|
| 512 | [−18.432, 7.138] | 0.0512% | 4.79% | 3.92 × 10⁻¹¹ | 0.669 / 0.0413 ms |
| 8192 | [−21.160, 6.391] | 0.0507% | 28.42% | 1.65 × 10⁻⁵ | 0.901 / 0.0667 ms |

A direct symmetric moment summary of total degree p in 128 dimensions requires binomial(128+p, p) features, each with one scalar and 128 value entries. Even degree two needs 8,385 features per head. Degree 32 needs about 4.65 × 10³³. The tested FP64 clipped Clenshaw implementation still reads all keys and values and has a fallback for invalid rows. The raw polynomial error and the clipped dense timing refer to different evaluations. No summary kernel or full decoder was warranted. [Intervals, errors, traffic and timings](jobs/2c7e166f-d8f1-4219-b960-0d71256498c5/result.json)

### 4. Are sampled fourth-pass coordinates cheap enough for a solve?

Let U be the rank-64 centered update basis and S select output coordinates. The system is A = SU and b = S(h₄ − h₃ − μ). Factor A = QR once and apply the cached least-squares map by back substitution, then add μ + Uc to h₃. Pivoting improves the 64-row condition number to 21.19 versus 487–1,077 for three random choices. With 128 rows it falls to 4.87.

The square solve achieved a relative sampled residual of 1.21 × 10⁻¹⁵ yet gave PPL 10.0994. The oversampled solve gave 8.9170. Even the projection with the true full update gave 8.7743. A small residual on the observed coordinates is insufficient for the unobserved ones.

Computing even one normalized final coordinate requires the full pre-normalization squared norm. Dense layer projections and the gated MLP mix channels through all 24 layers. No cheap independent observation path was found. The branch stopped with free oracle coordinates. The direct solve has no iterative preconditioner or stopping threshold. The diagnostic residual is ‖AC − B‖F / ‖B‖F. No nonsymmetric online system justified GMRES. [Conditioning and full oracle results](jobs/ddcc4a35-665b-43a0-8c3b-2533f8914e7a/result.json)

## Other rejection tests

| Property tested | Cheapest evidence | Decision |
|---|---|---|
| [Ball and coordinate bounds](jobs/e392bff7-cc2b-4f2a-aaf7-2a6e6249ca2e/result.json) might certify negligible mass for 64-row pages | At a 0.001 mass budget neither bound skipped a page. An oracle with exact masses could skip a median 17.19%. | Page metadata and sorting cannot repay their cost here. |
| [Nonnegative least squares](jobs/8388ea5b-cc00-49c9-8b92-91cc6a7470b8/result.json) might preserve the normalizer and eight value moments | Fitting 56 historical weights and keeping eight recent rows gave 19.50% median output error. Even selecting the exact top 64 each time left 9.30%. | No complete decoder trial. |
| [Product-metric SVD](jobs/ac1a6a4f-80d3-4e21-963d-d6e253be2e98/result.json) might make Chebyshev summaries small | At rank 3 the exact exponential still lost 67.42% in median relative output error. Rank 88 gave 10.90% before the quadratic approximation and 262.81% after it. | Feature compression failed before the kernel stage. |
| [Low-rank output bounds](jobs/347c8581-cbf3-485b-83e0-1178094cf963/result.json) might avoid reading most vocabulary rows | At rank 128, even knowing the true maximum could discard only 0.0144% of rows on average. Computing the projected scores alone costs at least 6.25% of the head. | No full decoder trial. |
| [Ordered butterfly reductions](jobs/c0ffdb2c-39c7-489d-a9e2-f9042111e759/result.json) might avoid RMS synchronization | Exact output bits, but chains of 192 paired RMS calls took 2.77%, 6.19% and 1.23% longer for batches 1, 4 and 8. | Component-only timing. |

## Interpretation and related work

The closest prior control is this project's [reusable decoder](../ouro-nla/METHODS.md#method-1), including its existing fixed tile and query-dependent padding. [Lu et al.](https://www.alphaxiv.org/abs/2611.05150) already studied exact kernel fusion for Ouro. [LoopKV](https://www.alphaxiv.org/abs/2611.04137) studies cache compression across loops. [Where KV-Cache Error Lives](https://www.alphaxiv.org/abs/2610.41825) examines error sensitivity in looped models. [RefineKV](https://www.alphaxiv.org/abs/2611.28171) is relevant to selective cache reads. [NVIDIA's attention interface](https://docs.nvidia.com/cudnn/latest/operations/Attention/) also supports explicit masking.

The specific comparison here tests using the live current key as a bound, separating stores, and restricting the support of dummy keys while retaining full live KV. This is a measurement of those changes on one pinned system. The search cannot establish priority or exclude unpublished implementations.
