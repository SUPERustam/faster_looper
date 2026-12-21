# Low-Rank Projection Updates for Looped Transformers

**Numerical Linear Algebra 2026 · Final project**

Potsatorn Choavaratana, Rushan Khamatyarov, Rustam Uzdenov

[Final presentation (10 slides)](https://docs.google.com/presentation/d/1K6pnWaEZKGnsQ4f6YlFIf5oY9DMdakC7V5xzj2kFZLU/edit)

## 1. Objective and findings

The frozen [ByteDance/Ouro-1.4B checkpoint](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) executes the same 24 transformer blocks four times, $H_{t+1}=F(H_t)$. Each pass recomputes dense attention and feed-forward projections. We aimed to retain four-pass quality while reducing median decode latency by at least 10%, with at most a 1% relative increase in perplexity.

- **Krylov extrapolation (slides 5–7).** Two directions after pass three preserved WinoGrande accuracy (710/1,011 versus 709/1,011), but took 3.42× as long as four full passes. Starting after pass two nearly halved candidate latency but lost 53 correct answers.
- **Anchored low-rank projections (slides 4, 8–9).** Higher ranks improved local reconstruction error, but rollout perplexity remained above the quality limit. On T4, pass-two reuse saved up to 7.60% of decode time at batch four with a 7.56% perplexity increase on the separate held-out workload. On H100, the selected rank-256 correction slowed decode and raised perplexity.
- **Reduced depth (slide 9).** Three dense passes cut H100 median decode latency by 24.67%, at the cost of a 7.43% relative perplexity increase. No tested approximation met both project targets.

## 2. Krylov prediction of the fourth pass (slides 5–7)

Let $v=H_3-H_2$ and $J=DF(H_3)$, where $F$ is one pass through the shared stack. The first-order estimate is $H_4-H_3\approx Jv$. Build an orthonormal basis $Q_k$ of $ \operatorname{span}\{v,Jv,\ldots,J^{k-1}v\} $ with Arnoldi and Jacobian-vector products (`torch.func.jvp`). The fitted predictor is $\widehat H_4=H_3+\|v\|Q_kc$. For $k=2$, the fitted coefficients are 0.04723 and 0.25785, estimated on 256 five-shot WinoGrande calibration questions. Build a fresh basis per candidate and use only each scored token's causal prefix.

| Method | Correct / 1,011 | Update energy captured | Median time to first token |
|---|---:|---:|---:|
| Three native passes | 694 | — | 40.31 ms |
| Four native passes | 709 | — | 53.19 ms |
| Three passes + 1 direction | 696 | 1.1% | 40.49 ms |
| Three passes + 2 directions | 710 | 29.7% | 182.07 ms |
| Three passes + 4 directions | 707 | 31.5% | 464.57 ms |

The two-direction predictor fixed 35 answers and spoiled 34. Captured energy is measured against the true fourth-pass update, which is available for the quality diagnostics. The timed shortcut builds its basis without executing pass four.

A second experiment starts with $v=H_2-H_1$ and approximates $H_4-H_2$. Fit shared coefficients on 256 training questions and choose the dimension on a separate 512-question development set. The selected $k=1$ predictor adds approximately $0.02574v$ to $H_2$ and needs zero JVPs.

| Method | Correct / 1,267 validation questions | Median time per candidate |
|---|---:|---:|
| Two native passes | 840 | 27.12 ms |
| Four native passes | 896 | 53.66 ms |
| Two passes + 1 direction | 843 | 27.73 ms |
| Two passes + 2 directions | 853 | 169.39 ms |
| Two passes + 4 directions | 846 | 449.36 ms |
| Two passes + 8 directions | 842 | 1,007.99 ms |
| Two passes + 16 directions | 835 | 2,135.23 ms |
| Two passes + 32 directions | 831 | 4,378.23 ms |

Compare timings and accuracy within each table. The two experiments use different question sets and timing definitions on H100.

| Evidence | Implementation | Saved measurements |
|---|---|---|
| Pass-three sweep | [Experiment](ouro-krylov/experiments/predict_from_h3.py) | [Metrics](ouro-krylov/results/h3_to_h4/metrics.csv), [question scores](ouro-krylov/results/h3_to_h4/questions.csv), [coefficients](ouro-krylov/results/h3_to_h4/coefficients.json), [calibration IDs](ouro-krylov/results/h3_to_h4/calibration_questions.json), [timings](ouro-krylov/results/h3_to_h4/timing.json) |
| Pass-two sweep | [Experiment](ouro-krylov/experiments/predict_from_h2.py) | [Development metrics](ouro-krylov/results/h2_to_h4/dev-metrics.csv), [validation metrics](ouro-krylov/results/h2_to_h4/validation-metrics.csv), [question scores](ouro-krylov/results/h2_to_h4/validation-questions.csv), [frozen choice](ouro-krylov/results/h2_to_h4/frozen.json), [protocol](ouro-krylov/results/h2_to_h4/protocol.json), [all raw results](ouro-krylov/results/h2_to_h4/) |

### Reproduce

The [Krylov study report](ouro-krylov/README.md) gives the complete protocol, split definitions, and timing procedures. The implementation uses [model loading and continuation scoring](ouro-krylov/model.py), [Arnoldi routines](ouro-krylov/krylov.py), [native benchmark](ouro-krylov/benchmark.py), and [pinned model/data preparation](ouro-krylov/prepare.py).

With Python and NumPy installed, verify both published tables on CPU using `cd ouro-krylov` and `python evaluate.py`. On an H100 80 GB with BF16 and PyTorch 2.11.0+cu128, reproduce from scratch in a fresh run directory:

```bash
cd ouro-krylov
python -m pip install -r requirements.txt
python prepare.py
python benchmark.py .runs/reproduction
python -m experiments.predict_from_h3 .runs/reproduction
python -m experiments.predict_from_h2 .runs/reproduction
```

## 3. Anchored projection updates (slides 2–4, 8–9)

At each physical layer, cache the exact gate/up projections at pass one. For a later pass, $\Delta x_t=x_t-x_1$ and $Wx_t=Wx_1+W\Delta x_t$. Fit a rank-$r$ approximation on calibration residuals, independently per layer, and reuse it on later passes. Pass one and prefill remain dense. Gate and up each map width 2,048 to 5,632. Stack their weights when fitting the joint projection.

| Method | Mathematical implementation |
|---|---|
| Direct input PCA (control) | Fit an orthonormal input basis $B$ on later-pass inputs and use $(WB)B^Tx_t$. |
| Anchored input PCA | Fit $B$ on residuals and use $Wx_1+(WB)B^T\Delta x_t$. |
| Output-space SVD | Fit $Q$ from leading left singular directions of $Y=W\Delta X$ and use $Wx_1+Q(Q^TW)\Delta x_t$. |
| Skeleton decomposition | Pivot on actual columns of $Y$ and orthonormalize the selected columns to obtain $Q$; use the same output-space projection formula. |
| Anchor reuse (rank zero) | Return the cached $Wx_1$. |

Precompute $WB$ or $Q^TW$ and store factors in the model-weight dtype. The two low-rank matrix products can then use compact GPU GEMMs. The fitted PCA and output-space bases in the early runs use block power iteration. Threshold anchored residual entries when $|\Delta x_{t,i}|\leq\epsilon_{\mathrm{dtype}}\operatorname{RMS}(\Delta x_t)$ using $\epsilon=2^{-7}$ for BF16 or $2^{-10}$ for FP16. Apply the same rule during fitting and inference. The thresholded residual still feeds dense low-rank factors. See [factorization code](ouro-anchored-updates/experiments/E06/code/projection.py), [runtime](ouro-anchored-updates/experiments/E06/code/ouro.py), [study driver](ouro-anchored-updates/experiments/E06/code/study.py), and [calibration and evaluation utilities](ouro-anchored-updates/experiments/E06/code/pilot.py).

### Hardware and measurement

Batch-one cached decode is typically memory-bandwidth limited. The presentation proposes cached factors, mixed precision, tensor-core-aligned ranks, operator fusion and CUDA Graphs to reduce memory traffic and launch overhead. On T4, full 8,192-token prefill exhausted memory; chunking at 512 queries retained the KV history and enabled the workload with 9,627 MiB peak allocation. Later gate/up projections accounted for 13.0% of one short-context instrumented replay. [Baseline report](ouro-anchored-updates/experiments/E00b/README.md), [profile](ouro-anchored-updates/runs/ouro-decode-436f5ee755/profile.json), [timing](ouro-anchored-updates/runs/ouro-decode-436f5ee755/timing.csv).

### Experiment and evidence index

Each completed chapter links its exact source snapshot, environment, timing samples, projection errors, quality scores and figures. The [shared protocol](ouro-anchored-updates/protocol.md) and [commit/run manifest](ouro-anchored-updates/commits.md) record the experimental design and provenance.

| Experiment | Outcome | Source and evidence |
|---|---|---|
| [E00 · Dense decode](ouro-anchored-updates/experiments/E00/README.md) | T4 baseline 120.56 ms/token at 512 tokens, batch one; long prefill exhausted memory. | [Code](ouro-anchored-updates/experiments/E00/code/), [run](ouro-anchored-updates/runs/ouro-decode-955659d4f3/) |
| [E00b · Chunked prefill](ouro-anchored-updates/experiments/E00b/README.md) | Completed all three workloads; measured eligible projection time. | [Code](ouro-anchored-updates/experiments/E00b/code/), [run](ouro-anchored-updates/runs/ouro-decode-436f5ee755/) |
| [E01 · Activation evolution](ouro-anchored-updates/experiments/E01/README.md) | Skipped; activation comparison code exists. | [Code](ouro-anchored-updates/experiments/E01/code/), [source record](ouro-anchored-updates/experiments/E01/SOURCE.md) |
| [E02 · Residual spectrum](ouro-anchored-updates/experiments/E02/README.md) | Skipped; proposed rank/error analysis. | [Study design](ouro-anchored-updates/experiments/E02/method.pdf) |
| [E03 · Exact correction](ouro-anchored-updates/experiments/E03/README.md) | Skipped; proposed full-rank anchor correction control. | [Study design](ouro-anchored-updates/experiments/E03/method.pdf) |
| [E04 · Anchor only](ouro-anchored-updates/experiments/E04/README.md) | Skipped as a standalone experiment; included as a later control. | [Study design](ouro-anchored-updates/experiments/E04/method.pdf) |
| [E05 · Direct low rank](ouro-anchored-updates/experiments/E05/README.md) | Direct PCA slower than dense. | [Code](ouro-anchored-updates/experiments/E05/code/), [run](ouro-anchored-updates/runs/ouro-decode-08e5af800e/) |
| [E06 · Anchored low rank](ouro-anchored-updates/experiments/E06/README.md) | Nine PCA, output-weighted and skeleton variants missed speed/quality targets. | [Code](ouro-anchored-updates/experiments/E06/code/), [run](ouro-anchored-updates/runs/ouro-decode-0c32aac3ef/) |
| [E07 · Projection weighting](ouro-anchored-updates/experiments/E07/README.md) | Reduced local error but worsened direct-control perplexity versus PCA. | [Code](ouro-anchored-updates/experiments/E07/code/), [direct run](ouro-anchored-updates/runs/ouro-decode-9f4d22340a/), [anchored run](ouro-anchored-updates/runs/ouro-decode-0c32aac3ef/) |
| [E08 · Pass sensitivity](ouro-anchored-updates/experiments/E08/README.md) | Pass two had the lowest validation perplexity increase among single-pass rank-32 corrections. | [Code](ouro-anchored-updates/experiments/E08/code/), [run](ouro-anchored-updates/runs/ouro-decode-76ae91915b/) |
| [E09 · Layer allocation](ouro-anchored-updates/experiments/E09/README.md) | Mean-rank-32 allocation yielded uniform rank. | [Code](ouro-anchored-updates/experiments/E09/code/), [run](ouro-anchored-updates/runs/ouro-decode-0627a8246b/) |
| [E09b · Mean rank 64](ouro-anchored-updates/experiments/E09b/README.md) | Nonuniform allocation improved local objective but worsened held-out perplexity. | [Code](ouro-anchored-updates/experiments/E09b/code/), [run](ouro-anchored-updates/runs/ouro-decode-00f1b51e68/) |
| [E10 · End-to-end T4](ouro-anchored-updates/experiments/E10/README.md) | Rank-32 correction slower and worse in quality than reuse. | [Code](ouro-anchored-updates/experiments/E10/code/), [run](ouro-anchored-updates/runs/ouro-decode-f8ee713c46/) |
| E05–E10 · Two H100s | Rank sweep, pass schedules, allocation, frozen test and GSM8K. | [Protocol](ouro-anchored-updates/protocol.md#jh-execution-of-e05e10), [run](ouro-anchored-updates/runs/e05-e10-d60g2mcf/), [source revision](ouro-anchored-updates/commits.md) |

### Rank sweeps (slide 8)

Fit using 160 WikiText-2 calibration articles, validate on 48 separate articles and reserve 48 test articles. Trace 64 single-token steps after 128 prefix tokens. Sweep ranks 16, 32, 64, 128, 256, 512 and 1,024; measure relative RMS projection error (on fixed dense inputs) and next-token perplexity (with modified caches). Increasing rank generally improves the local reconstruction objective, but errors propagate through subsequent nonlinear blocks and recurrent passes. None of the corrected variants qualified at the 1% perplexity threshold. The exploratory selection minimized validation KL and chose anchored PCA rank 256 on pass two only.

[Validation local errors](ouro-anchored-updates/runs/e05-e10-d60g2mcf/validation-local.csv) · [Validation perplexity](ouro-anchored-updates/runs/e05-e10-d60g2mcf/validation-quality.csv) · [Variant schedules](ouro-anchored-updates/runs/e05-e10-d60g2mcf/variants.json) · [Frozen selection](ouro-anchored-updates/runs/e05-e10-d60g2mcf/selection.json) · [Validation timing](ouro-anchored-updates/runs/e05-e10-d60g2mcf/validation-timing.csv)

### End-to-end H100 results (slide 9)

| Variant | Median decode (512 tokens, batch 1) | Test perplexity | Relative PPL increase |
|---|---:|---:|---:|
| Four dense passes | 49.07 ms | 8.97 | 0% |
| Direct PCA control | 49.63 ms | 14.13 | 57.66% |
| Anchor reuse control | 48.82 ms | 9.64 | 7.53% |
| Anchored PCA rank 256, pass 2 | 53.62 ms | 11.68 | 30.25% |
| Three dense passes | 36.96 ms | 9.63 | 7.43% |

[Timing table](ouro-anchored-updates/runs/e05-e10-d60g2mcf/test-timing.csv) · [Test quality](ouro-anchored-updates/runs/e05-e10-d60g2mcf/test-quality.csv) · [Per-article scores](ouro-anchored-updates/runs/e05-e10-d60g2mcf/test-articles.csv) · [Figure](ouro-anchored-updates/jh-comparison.pdf) · [Plot script](ouro-anchored-updates/analysis/plot_jh.py)

The slide also reports native and fused dense perplexity of 9.69. The archived H100 test table above gives 8.97 for dense. The [CUDA Graph E11 pilot](https://github.com/SUPERustam/faster_looper/tree/experiment/ouro-cuda-graph-e11/ouro-anchored-updates/experiments/E11) contains a fused gate/up dense implementation and eager-versus-graph benchmark. Retrieve the local branch implementation with `git show experiment/ouro-cuda-graph-e11:ouro-anchored-updates/experiments/E11/benchmark.py`. Its numeric output is missing from this checkout, so the 9.69 figure remains presentation-only evidence here. The [GSM8K data](ouro-anchored-updates/runs/e05-e10-d60g2mcf/gsm.csv) use a strict answer-format scorer with poor parsing coverage; they cannot establish reasoning accuracy independently.

### Reproduce the projection experiments

1. Use the pinned checkpoint above and the exact environment of the target run, including the recorded dtype. The two-H100 run used PyTorch 2.11.0+cu128, Transformers 4.57.1 and BF16; the T4 snapshots package Transformers 4.56.2. See [H100 environment](ouro-anchored-updates/runs/e05-e10-d60g2mcf/environment-0.json) and [T4 environment](ouro-anchored-updates/runs/ouro-decode-f8ee713c46/environment.json).
2. Open the experiment's `code/` directory from the index, install its [locked dependencies](ouro-anchored-updates/experiments/E10/code/uv.lock) and run `python check.py` for the CPU algebra checks. Run `python study.py` in the matching CUDA/Kaggle environment, or use `python controller.py` from that directory to submit and collect a private Kaggle GPU run. The controller needs Kaggle credentials and writes collected outputs to the path configured in the script.
3. Use the [protocol](ouro-anchored-updates/protocol.md) to match splits, seed 7, residual rounding, rank, pass schedule, batch and context length. Each paired timing round uses fresh caches, synchronized logits and identical token IDs. Record median/p95 latency, throughput, peak memory, perplexity, KL and top-1 agreement. Bootstrap paired replays or articles for confidence intervals.
4. For the full two-H100 sweep, the original revision `826e24b` is recorded in [commits.md](ouro-anchored-updates/commits.md) and the complete settings in [variants.json](ouro-anchored-updates/runs/e05-e10-d60g2mcf/variants.json). That source revision is absent from this checkout, so the T4 snapshots and documented protocol provide the available implementation reference for reimplementing the full sweep. The archived H100 run retains raw paired timings and article scores.
5. Rebuild the figures using [analysis scripts](ouro-anchored-updates/analysis/), including [paired T4 interval analysis](ouro-anchored-updates/analysis/summarize_confirmation.py) and [H100 plotting](ouro-anchored-updates/analysis/plot_jh.py). See the [study report](ouro-anchored-updates/README.md), [conclusions](ouro-anchored-updates/conclusions.md), and [T4 comparison CSV](ouro-anchored-updates/comparison.csv).

## 4. Team contributions (slide 10)

| Team member | Contribution |
|---|---|
| **Rushan Khamatyarov** | Investigated loop behavior and the accuracy plateau after the fourth iteration using Krylov subspaces. Produced convergence and accuracy graphs. [Krylov experiments and evidence](ouro-krylov/README.md). |
| **Rustam Uzdenov** | Optimized loop execution using SVD, skeleton decomposition and related projection techniques. Produced performance benchmarks and speedup graphs. [Anchored-update experiments and evidence](ouro-anchored-updates/README.md). |
| **Potsatorn Choavaratana** | Formulated and adapted the mathematical models and algorithms, adapted them for GPU/CUDA efficiency with cached low-rank projections, mixed precision and tensor-core-aligned ranks, and compiled the mathematical derivations. [Projection methods and protocol](ouro-anchored-updates/protocol.md). |

Contribution attribution is from [slide 10 of the final presentation](https://docs.google.com/presentation/d/1K6pnWaEZKGnsQ4f6YlFIf5oY9DMdakC7V5xzj2kFZLU/edit#slide=id.h4300a82ed59fe216_9_0).

Experiment history stays on the `orx/e*` branches. This branch is the published record. See the [source provenance](ouro-anchored-updates/commits.md) for the original revisions.
