# E06 · Anchored low rank

**Is the change easier to compress?**

The decomposition $Wx_1+WBB^T(x_t-x_1)$ keeps even those components of the first input that lie outside the fitted subspace. The implementation applies this correction to the rounded first-pass delta, so both rounding and projection affect the result.

![First pass x₁ → Cache Wx₁ → Exact anchor. Delta x(t) − x₁ → Bᵀ then WB → Add to anchor.](method.svg)

*Read each row from left to right. This schematic describes the computation.* [Vector PDF](method.pdf)

## Procedure

Fit $B$ per layer on first-pass differences pooled across passes 2–4. Use block power iteration to approximate the leading input singular directions in the model-weight dtype. Before fitting, round entries at or below $\epsilon_{\mathrm{dtype}}\operatorname{RMS}(\Delta x_t)$ to zero. Apply the same rounding at decode time. Compute the coefficients once per layer and share them between gate and up. Add the correction before SwiGLU and keep prefill dense.

## How to interpret the result

At the same projection error, divide the required direct rank by the anchored rank. Values above one indicate a rank advantage. Check that the saved work survives anchor traffic and extra launches.

## Tesla T4 screen

The first T4 screen fits PCA to first-pass residuals at ranks 32, 128 and 256. The model-dtype fit and decode both zero entries with magnitude at most the dtype epsilon times the residual RMS. The shared screen uses 16 calibration, 8 validation and 8 test articles and times 32 decoded steps at batch one after 512 prompt tokens.

The first screen used one Tesla T4 in BF16. Dense median decode time was 125.95 ms/token at batch one after 512 cached tokens. Quality was evaluated on 128 held-out WikiText-2 tokens. Latency came from five matched 32-token rounds after two warm-ups.

| Candidate | Rank | Median decode (ms/token) | Held-out perplexity |
|---|---:|---:|---:|
| Dense | — | 125.95 | 11.59 |
| Anchor only | 0 | 122.03 | 107.51 |
| Anchored PCA | 32 | 148.55 | 474.38 |
| Anchored output weighting | 32 | 148.13 | 1,180.92 |
| Anchored skeleton | 32 | 149.10 | 837.66 |

![Projection error and quality versus latency](../../runs/ouro-decode-0c32aac3ef/anchored-comparison.svg)

*Left shows median relative RMS across 72 layer/pass cells at each rank. Right shows mean next-token KL over 128 held-out tokens. The dashed line marks dense latency. This is one GPU session and one seed.*

Across ranks 32, 128 and 256, all nine corrections ran 17.2–18.6% slower than the dense control. The output-weighted rank-256 fit had the lowest median local projection error (0.465). Rank-32 PCA gave the lowest end-to-end perplexity among the corrections. A dense-state projection error cannot account for changes that accumulate during autoregressive decoding. This benchmark does not isolate the runtime cost of the residual threshold or any other single operation.

[Raw timing](../../runs/ouro-decode-0c32aac3ef/timing-raw.json) · [Summary CSV](../../runs/ouro-decode-0c32aac3ef/timing.csv) · [PCA quality](../../runs/ouro-decode-0c32aac3ef/quality-pca.csv) · [Weighted quality](../../runs/ouro-decode-0c32aac3ef/quality-weighted.csv) · [Skeleton quality](../../runs/ouro-decode-0c32aac3ef/quality-skeleton.csv) · [PDF](../../runs/ouro-decode-0c32aac3ef/anchored-comparison.pdf)

## Evidence from two H100s on JH

At rank 64, anchoring reduced the pooled validation projection error from 50.44% to 47.51%. At rank 1,024 the direction reversed, with 27.38% anchored versus 25.87% direct. At that rank, applying the correction on all three later passes yielded validation perplexity of 1,644.22. The local estimate holds the input fixed, while each later layer in a rollout receives the previous layer’s modified output.

[Local projection errors](../../runs/e05-e10-d60g2mcf/validation-local.csv) · [Validation quality](../../runs/e05-e10-d60g2mcf/validation-quality.csv) · [Validation timing](../../runs/e05-e10-d60g2mcf/validation-timing.csv) · [Held-out comparison](../E10/README.md)

[T4 code](code/) · [T4 commit](SOURCE.md) · [Shared H100 commit and run](../../commits.md)

[Study index](../../README.md) · [Shared protocol](../../protocol.md)
