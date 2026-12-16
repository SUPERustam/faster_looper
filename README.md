# Ouro anchored projection study

Start with [the comparison protocol](protocol.md). Generate the eleven illustrated chapters in a dedicated folder with `python guide.py study-guide` (Graphviz required). The chapter generator preserves the evidence section when run again.

The baseline uses a local submission controller and a private GPU script on Kaggle. Only the listed source files travel to the GPU. The controller reads existing Kaggle credentials locally. The first run tests the unmodified four-pass decoder, records raw token timings and saves a separate profile. The plotting code reads those measurements directly. Left panel intervals resample 20 repetitions, with one seed. Right panel is one instrumented replay at batch one and 512 cached tokens. Other time includes instrumentation overhead.

Run `python check.py` with PyTorch and NumPy for the CPU algebra tests. The full checkpoint checks run on Kaggle before measurements. The inherited pilot utilities implement capture, fitting and rollout for subsequent experiments. The baseline does not execute those stages.

## E06–E07 early first-pass comparison

The model computes pass one densely and caches each layer's gate and up
projections. Passes 2–4 use a low-rank correction fitted on the difference
from the first pass. The same per-token threshold applies during calibration
and decode. Entries whose magnitude is at most the model dtype epsilon times
the delta RMS become zero. The products still use dense low-rank factors.

Compare input-side PCA via block power iteration (E06), output-side fitting via
block power iteration on projected deltas (E07), and a skeleton basis built
by pivoting among actual projected calibration columns. The first two fits
approximate leading singular directions. Captured inputs, delta operations,
calibration tensors, and saved factors use the model-weight dtype. Error and
quality summaries can use FP32. The reduced-precision decomposition uses
tensor operations in that dtype, with normal backend kernel accumulation.

The early WikiText-2 panel uses 16 calibration, 8 validation, and 8 held-out
test articles, with 128 prefix tokens and 16 replayed tokens per article.
The ranks are 32, 128, and 256. Paired timing uses batch one at 512 cached
tokens, with 32 decode steps, two warm-up rounds, and five measured rounds.
Each arm receives a fresh cache. The run exports the validation and held-out
projection errors, held-out next-token KL and perplexity, synchronized decode
timing, and a paired quality and latency figure.

## E08 pass sensitivity

Keep the pooled residual PCA fit and its rank-32 prefix fixed. Apply it to
pass 2, 3 or 4 individually and to all three together. Compare with dense
decoding in the same timing rounds. Report validation perplexity because the
test-panel result from the previous screen informed the choice of rank.

## E09 matched-budget allocation

Apply the pooled PCA residual correction to pass four. Compare uniform rank
32 with a greedy allocation of the same 768 total rank units. Choose
32-unit increments by the reduction in validation relative squared projection
error, breaking ties by physical layer index. Rank zero uses anchor reuse
for that layer. Evaluate on a separate test split and pair both timing arms
with dense decoding. The rank column for allocated runs records the cap of
256. The actual per-layer ranks are in the exported allocation CSV.

## E09b nonuniform allocation

Raise the mean rank to 64, the lowest budget in the saved validation sweep
that selected different ranks across layers. Keep the same calibration,
pass-four intervention, and timing protocol.
