"""Compare uniform and validation-selected ranks under a fixed correction budget."""
from argparse import Namespace
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import csv

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download

import data
from check import check_model, check_projection
from ouro import CODE_BLOBS, MODEL_REVISION, DecodeIntervention, load_model
from pilot import (
    DATA_DIR, calibrate, capture, configurations, rollout, timed_replay, write_csv, write_json,
)

MODEL = Path("/tmp/Ouro-1.4B")
DEVICE = "cuda:0"
RANKS = tuple(range(32, 257, 32))
UNIFORM_RANK = 64
TIMING_CONTEXT = 512
TIMING_STEPS = 32


def timing(model, tokenizer, layers, variants):
    tokens = []
    for article in data.articles(DATA_DIR, "test"):
        tokens.extend(tokenizer.encode(article, add_special_tokens=False, verbose=False))
        if len(tokens) >= TIMING_CONTEXT + TIMING_STEPS:
            break
    ids = torch.tensor([tokens[:TIMING_CONTEXT + TIMING_STEPS]], device=DEVICE)
    raw = []
    for repeat in range(-2, 5):
        offset = (repeat + 2) % len(variants)
        order = variants[offset:] + variants[:offset]
        for name, arm, rank, factors in order:
            intervention = (
                nullcontext() if arm == "dense"
                else DecodeIntervention(model, layers, arm, (4,), rank, factors, round_deltas=True)
            )
            with intervention as patch:
                prefill_ms, times, peak = timed_replay(
                    model, ids, TIMING_CONTEXT, TIMING_STEPS, 4, patch, DEVICE
                )
            if repeat >= 0:
                raw.append(dict(arm=name, rank=rank, repeat=repeat,
                                prefill_ms=prefill_ms, token_ms=times, peak_mib=peak))
        print(f"REPLAY {repeat + 3}", flush=True)

    rows = []
    for name, _, rank, _ in variants:
        samples = [row for row in raw if (row["arm"], row["rank"]) == (name, rank)]
        times = np.array([row["token_ms"] for row in samples])
        rows.append(dict(
            arm=name, rank=rank, batch=1, context=TIMING_CONTEXT,
            median_ms_per_step=np.median(times), p95_ms_per_step=np.quantile(times, .95),
            tokens_per_second=1000 / times.mean(),
            median_prefill_ms=np.median([row["prefill_ms"] for row in samples]),
            peak_mib=max(row["peak_mib"] for row in samples),
        ))
    write_csv(Path("timing.csv"), rows)
    write_json(Path("timing-raw.json"), raw)


def compare(model, tokenizer, dtype, run):
    layers = tuple(range(len(model.model.layers)))
    passes = (2, 3, 4)
    args = Namespace(
        run=run, device=DEVICE, dtype=str(dtype), layers=layers, data=DATA_DIR,
        calibration=16, validation=8, test=8, steps=16, context=128,
        seed=7, shard=0, shards=1, fit_passes=passes, passes=passes,
        ranks=(32, 128, 256), rcond=1e-6, block_size=128, projection_arms=("anchored",),
        limit=None, batch_size=1, split="validation", model_dtype_calibration=True,
    )
    print("Tracing held-out and calibration prompts", flush=True)
    capture(args, model, tokenizer)
    args.objective = args.fit_name = "pca"
    args.ranks = RANKS
    calibrate(args, model)
    projection_csv = run / "pca" / "projection.csv"
    copyfile(projection_csv, "projection-pca.csv")
    with projection_csv.open() as handle:
        error = {(int(row["layer"]), int(row["rank"])): float(row["relative_rms"]) ** 2
                 for row in csv.DictReader(handle)
                 if row["split"] == "validation" and row["pass"] == "4"
                 and row["arm"] in ("anchor", "anchored")}
    selected = allocate(error, layers, increments=len(layers) * (UNIFORM_RANK // 32))
    write_csv(Path("layer-ranks.csv"), [dict(layer=layer, uniform_rank=UNIFORM_RANK, selected_rank=selected[layer])
                                        for layer in layers])
    args.ranks = (256,)
    full = next(f for arm, _, f in configurations(args, model, layers) if arm == "anchored")
    variants = [("dense", "dense", 0, None)]
    for name, ranks in (("uniform", dict.fromkeys(layers, UNIFORM_RANK)), ("selected", selected)):
        compact = {layer: (left[:, :ranks[layer]].contiguous(), right[:ranks[layer]].contiguous())
                   for layer, (left, right) in full.items()}
        config = copy(args)
        config.passes = (4,)
        config.split = "test"
        config.label = f"quality-{name}"
        rollout(config, model, variants=[("dense", 0, None), ("anchored", 256, compact)])
        for suffix in (".csv", "-paired.csv", ".json"):
            filename = config.label + suffix
            copyfile(run / filename, filename)
        variants.append((name, "anchored", 256, compact))
    copyfile(run / "traces.json", "traces.json")
    timing(model, tokenizer, layers, variants)


def allocate(error, layers, increments):
    """Add equal-cost rank increments by validation relative squared-error reduction."""
    ranks = dict.fromkeys(layers, 0)
    for _ in range(increments):
        eligible = (layer for layer in layers if ranks[layer] < RANKS[-1])
        layer = max(eligible, key=lambda layer: (
            error[layer, ranks[layer]] - error[layer, ranks[layer]+32], -layer
        ))
        ranks[layer] += 32
    return ranks


@torch.inference_mode()
def main():
    assert torch.cuda.is_available(), "Kaggle GPU required"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("highest")
    write_json(Path("environment.json"), dict(
        gpu=torch.cuda.get_device_name(), dtype=str(dtype), torch=torch.__version__,
        transformers=transformers.__version__, revision=MODEL_REVISION, data=data.REVISION, seed=7,
        calibration_dtype=str(dtype), delta_threshold="dtype epsilon times delta RMS",
    ))
    check_projection()
    snapshot_download("ByteDance/Ouro-1.4B", revision=MODEL_REVISION, local_dir=MODEL,
                      allow_patterns=[*CODE_BLOBS, "model.safetensors"])
    data.fetch(DATA_DIR, data.HUB_ENDPOINT)
    check_model(MODEL, DEVICE, dtype)
    torch.cuda.empty_cache()
    model, tokenizer = load_model(MODEL, DEVICE, dtype)
    with TemporaryDirectory() as temp:
        compare(model, tokenizer, dtype, Path(temp) / "trace")
    from charts import pass_comparison, layer_allocation
    pass_comparison(["uniform", "selected"], ["Dense", "Uniform", "Selected"], "Held-out")
    layer_allocation()


if __name__ == "__main__":
    main()
