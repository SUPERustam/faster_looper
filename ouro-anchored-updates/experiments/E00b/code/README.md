# Ouro anchored projection study

Start with [the comparison protocol](protocol.md). Generate the eleven illustrated chapters in a dedicated folder with `python guide.py study-guide` (Graphviz required). The chapter generator preserves the evidence section when run again.

The baseline uses a local submission controller and a private GPU script on Kaggle. Only the listed source files travel to the GPU. The controller reads existing Kaggle credentials locally. The first run tests the unmodified four-pass decoder, records raw token timings and saves a separate profile. The plotting code reads those measurements directly. Left panel intervals resample 20 repetitions, with one seed. Right panel is one instrumented replay at batch one and 512 cached tokens. Other time includes instrumentation overhead.

Run `python check.py` with PyTorch and NumPy for the CPU algebra tests. The full checkpoint checks run on Kaggle before measurements. The inherited pilot utilities implement capture, fitting and rollout for subsequent experiments. The baseline does not execute those stages.
