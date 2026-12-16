"""Early matched comparison of three first-pass-anchored factors on Kaggle."""
from argparse import Namespace
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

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
METHODS = ("pca", "weighted", "skeleton")
TIMING_CONTEXT = 512
TIMING_STEPS = 32


def timing(model, tokenizer, layers, passes, variants):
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
                else DecodeIntervention(model, layers, arm, passes, rank, factors, round_deltas=True)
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
        limit=None, batch_size=1, split="test", model_dtype_calibration=True,
    )
    print("Tracing held-out and calibration prompts", flush=True)
    capture(args, model, tokenizer)
    variants = [("dense", "dense", 0, None), ("anchor", "anchor", 0, None)]
    for method in METHODS:
        config = copy(args)
        config.objective = config.fit_name = method
        config.label = f"quality-{method}"
        print(f"Fitting {method}", flush=True)
        calibrate(config, model)
        copyfile(run / method / "projection.csv", f"projection-{method}.csv")
        print(f"Evaluating {method}", flush=True)
        rollout(config, model)
        for suffix in (".csv", "-paired.csv", ".json"):
            filename = config.label + suffix
            copyfile(run / filename, filename)
        variants.extend((method, arm, rank, factors)
                        for arm, rank, factors in configurations(config, model, layers)
                        if arm == "anchored")
    copyfile(run / "traces.json", "traces.json")
    timing(model, tokenizer, layers, passes, variants)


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
    from charts import anchored_comparison
    anchored_comparison(METHODS)


if __name__ == "__main__":
    main()
