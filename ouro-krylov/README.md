# Can Krylov directions replace Ouro’s fourth pass?

We tested two shortcuts on frozen **ByteDance/Ouro-1.4B** with five-shot WinoGrande. Neither gave a convincing improvement in both latency and accuracy. Starting after pass three preserved the number of correct answers within one question but took 3.42× as long. Starting after pass two nearly halved the time per candidate and lost 53 correct answers.

These are the original H100 measurements from the Krylov section of the NLA presentation, pages 5–7. The scripts here consolidate the original research code. The tables were rebuilt from saved scores and timings. The two experiments used different question sets and different timers, so compare rows **within each table**.

## Starting after pass three

| Method | Correct / 1,011 | Captured energy | Median time to first token |
|---|---:|---:|---:|
| Three native passes | 694 | — | 40.31 ms |
| Four native passes | 709 | — | 53.19 ms |
| Three passes + k=1 | 696 | 1.1% | 40.49 ms |
| Three passes + k=2 | 710 | 29.7% | 182.07 ms |
| Three passes + k=4 | 707 | 31.5% | 464.57 ms |

For each candidate, let $F$ be one pass through the shared transformer, $v=H_3-H_2$ and $J=DF(H_3)$. A first-order expansion of $F(H_3)-F(H_3-v)$ motivates using $Jv$ to estimate $H_4-H_3$. Arnoldi orthonormalizes the directions $v,Jv,\ldots,J^{k-1}v$ into $Q_k$. We compute the products with `torch.func.jvp` and keep the linearization point fixed.

We predicted $\widehat H_4=H_3+\lVert v\rVert Q_k c$. We averaged the normalized projection coefficients over scored prefixes within each candidate, then over both candidates of 256 calibration questions from validation. The remaining 1,011 questions supplied the comparison. The first two fitted coefficients were 0.04723 and 0.25785. The two-direction estimate fixed 35 answers and spoiled 34 relative to four passes. Its one-question lead is descriptive, since we compared all three sizes on this split.

Captured energy is the fraction of the squared true update norm in the basis. It measures the best projection available with the true target. The predictor uses frozen coefficients. The quality run uses the fourth state for diagnostics and reference scores. Timed prediction uses only three native passes and the required JVPs. Timing covers an uncached prompt through the head and argmax, with four measured repeats at four prompt lengths after warm-up.

[Code](experiments/predict_from_h3.py) · [Metrics](results/h3_to_h4/metrics.csv) · [Question scores](results/h3_to_h4/questions.csv) · [Coefficients](results/h3_to_h4/coefficients.json) · [Timing samples](results/h3_to_h4/timing.json)

## Starting after pass two

| Method | Dev correct / 512 | Validation correct / 1,267 | Median time per candidate |
|---|---:|---:|---:|
| Two native passes | 419 | 840 | 27.12 ms |
| Four native passes | 439 | 896 | 53.66 ms |
| Two passes + k=1 | 418 | 843 | 27.73 ms |
| Two passes + k=2 | 410 | 853 | 169.39 ms |
| Two passes + k=4 | 402 | 846 | 449.36 ms |
| Two passes + k=8 | 404 | 842 | 1,007.99 ms |
| Two passes + k=16 | 401 | 835 | 2,135.23 ms |
| Two passes + k=32 | 401 | 831 | 4,378.23 ms |

Here $v=H_2-H_1$, $J=DF(H_2)$ and the target is $H_4-H_2$. We fit shared coefficients by least squares on 256 training questions, with equal candidate weights and equal prefix weights within each candidate. We chose **k=1** on 512 separate training questions by accuracy, breaking ties by latency and then smaller k. We froze that choice before this sweep's validation run. Earlier experiments had already examined validation.

The chosen shortcut uses zero JVPs. It adds approximately $0.02574(H_2-H_1)$ to $H_2$. It gained three answers over simply stopping after two passes. Quality evaluation reused nested bases up to k=32. Timings built each size independently and included native passes, basis construction, the head and scoring the full continuation. Each median covers four development candidates with one warm-up and three measured repeats each. The recorded runs split timing groups across two H100s. Both tables use batch one for timing. Neither measures cached generation throughput.

[Code](experiments/predict_from_h2.py) · [Development](results/h2_to_h4/dev-metrics.csv) · [Validation](results/h2_to_h4/validation-metrics.csv) · [Question scores](results/h2_to_h4/validation-questions.csv) · [Frozen choice](results/h2_to_h4/frozen.json)

## Verify the published results on CPU

Run from `ouro-krylov/` with Python and NumPy installed.

```bash
python evaluate.py
```

This checks both candidates' scores, signed margins, paired gains and losses, accuracy, energy averages, development selection and timing medians. A positive margin favors the correct candidate. Ties choose the first candidate. The saved files contain numeric evidence only. Recomputing projections or model scores requires the model and dataset.

## Run both experiments from scratch

Use a CUDA environment with BF16 support and enough memory for the native model, an FP32 copy and the basis. The original measurements used PyTorch 2.11.0+cu128 on H100 80 GB. Install a matching CUDA build of PyTorch first. The model loader runs the checkpoint's Python code from the revision pinned in [prepare.py](prepare.py). Set `HF_ENDPOINT` before downloading if using a Hugging Face mirror.

```bash
cd ouro-krylov
python -m pip install -r requirements.txt
python prepare.py
python benchmark.py .runs/reproduction
python -m experiments.predict_from_h3 .runs/reproduction
python -m experiments.predict_from_h2 .runs/reproduction
```

Use a fresh run directory each time. The default download location is `.cache/` inside this directory, configurable with `OURO_DATA`. The benchmark recreates the native two-, three- and four-pass scores, checks prompt tokenization and builds the splits. Each experiment writes to a new subdirectory under the run directory. The two scripts run independently after the benchmark. The H2 script processes both original shards sequentially on one visible GPU. Latencies depend on hardware and software versions.

[model.py](model.py) handles Ouro states and continuation scoring. [krylov.py](krylov.py) contains the original short and long Arnoldi routines with their respective reduction orders. Both experiments restrict each scored token to its causal prefix. [evaluate.py](evaluate.py) fits H2 coefficients, selects k and builds the reports. Run Python with assertions enabled so the consistency checks execute.
