# Ouro anchored projection study

Start with [the comparison protocol](protocol.md). Generate the eleven illustrated chapters in a dedicated folder with `python guide.py study-guide` (Graphviz required). The chapter generator preserves the evidence section when run again.

The baseline uses a local submission controller and a private GPU script on Kaggle. Only the listed source files travel to the GPU. The controller reads existing Kaggle credentials locally. The first run tests the unmodified four-pass decoder, records raw token timings and saves a separate profile. The plotting code reads those measurements directly. Left panel intervals resample 20 repetitions, with one seed. Right panel is one instrumented replay at batch one and 512 cached tokens. Other time includes instrumentation overhead.

Run `python check.py` with PyTorch and NumPy for the CPU algebra tests. The full checkpoint checks run on Kaggle before measurements. The inherited pilot utilities implement capture, fitting and rollout for subsequent experiments. The baseline does not execute those stages.

## Direct-input control

The factorized map consumes the current FFN input in recurrent passes 2–4. Pass one is dense. It applies the same calibration objective, article splits, factor dtype, rank grid, and schedule as the anchored comparison. The dense reference runs alongside the candidate in each timing round. GPU assignment and calibration dtype are recorded with each result.

The early screen uses 16 calibration, 8 validation and 8 held-out articles with 16 replayed tokens each, ranks 32, 128 and 256, and paired timing at batch one with 512 cached tokens. Save decode timings, next-token perplexity and KL, projection errors and a comparison figure.
