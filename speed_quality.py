"""Measure pass-four decode speed and held-out quality for every method and rank."""
import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import numpy as np
import torch

from data import articles
from forward_benchmark import CASES, arm, write_csv
from ouro import MODEL_REVISION, load_model
from pilot import logits_replay, open_run, timed_replay

RANKS = (32, 64, 128, 256, 512, 1024)


def load_variants(fit, layers):
    variants = {("native", 0): None, ("dense", 0): None, ("anchor", 0): None}
    for layer in range(layers):
        saved = torch.load(fit / f"{layer:02}.pt", map_location="cpu", weights_only=True)
        for method in ("direct", "anchored"):
            left, right = saved[method]
            if min(left.shape[1], right.shape[0]) < max(RANKS):
                raise ValueError(f"{fit} lacks rank {max(RANKS)} for {method} in layer {layer}")
            for rank in RANKS:
                factors = variants.setdefault((method, rank), {})
                factors[layer] = (left[:, :rank].contiguous().to("cuda", torch.bfloat16),
                                  right[:rank].contiguous().to("cuda", torch.bfloat16))
    return variants


def decoder(model, key, variants):
    method, rank = key
    if method == "native":
        return nullcontext(None)
    return arm(model, method, variants[key], rank)


def measure_quality(model, variants, run, out):
    meta = open_run(run)
    context, steps = meta["context"], meta["steps"]
    prompts = json.loads((run / "prompts.json").read_text())["test"]
    rows = []
    for start in range(0, len(prompts), 8):
        batch = prompts[start:start + 8]
        ids = torch.tensor([article["ids"] for article in batch], device="cuda")
        targets = ids[:, context + 1:context + steps + 1]
        reference = logits_replay(model, ids, context, steps)
        native_top1 = reference.argmax(-1)
        for key in variants:
            method, rank = key
            if method == "native":
                logits = reference
            else:
                with decoder(model, key, variants) as patch:
                    logits = logits_replay(model, ids, context, steps, patch)
            if method == "dense" and not torch.equal(reference, logits):
                raise RuntimeError("The matched dense decoder diverged from native Ouro.")
            nll = -logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            top1 = logits.argmax(-1)
            for i, article in enumerate(batch):
                rows.append(dict(method=method, rank=rank, article=article["article_sha256"],
                                 tokens=steps, nll_sum=nll[i].double().sum().item(),
                                 correct=(top1[i] == targets[i]).sum().item(),
                                 native_agree=(top1[i] == native_top1[i]).sum().item()))
        print(f"Quality: {start + len(batch)}/{len(prompts)} articles", flush=True)
    write_csv(out / "quality-per-article.csv", rows)
    scores = []
    for method, rank in variants:
        group = [r for r in rows if (r["method"], r["rank"]) == (method, rank)]
        tokens = sum(r["tokens"] for r in group)
        scores.append(dict(method=method, rank=rank, tokens=tokens,
                           perplexity=math.exp(sum(r["nll_sum"] for r in group) / tokens),
                           accuracy=sum(r["correct"] for r in group) / tokens,
                           native_agreement=sum(r["native_agree"] for r in group) / tokens))
    write_csv(out / "quality.csv", scores)


def summarize(records, variants):
    summaries = []
    rng = np.random.default_rng(42)
    for batch, context in CASES:
        case = [r for r in records if (r["batch"], r["context"]) == (batch, context)]
        native = {r["repeat"]: median(r["token_ms"]) for r in case if r["method"] == "native"}
        for method, rank in variants:
            group = [r for r in case if (r["method"], r["rank"]) == (method, rank)]
            times = np.concatenate([r["token_ms"] for r in group])
            ratios = [100 * (median(r["token_ms"]) / native[r["repeat"]] - 1) for r in group]
            draws = np.median(rng.choice(ratios, (10000, len(ratios))), axis=1)
            lo, hi = np.quantile(draws, [.025, .975])
            summaries.append(dict(method=method, rank=rank, batch=batch, context=context,
                                  median_ms=np.median(times), p95_ms=np.quantile(times, .95),
                                  tokens_per_second=1000 * batch / np.median(times),
                                  vs_native_pct=median(ratios), ci_low=lo, ci_high=hi))
    return summaries


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/tmp/Ouro-1.4B"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fit-name", default="weighted-forward-r1024")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    model, tokenizer = load_model(args.model, "cuda:0", torch.bfloat16)
    variants = load_variants(args.run / args.fit_name, len(model.model.layers))
    steps = 32
    settings = dict(revision=MODEL_REVISION, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    dtype="bf16", attention="sdpa", passes=4, corrected_pass=4, layers=24, ranks=RANKS,
                    fit=args.fit_name, timing_steps=steps, measured_repeats=10, timing_order_seed=7)
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    measure_quality(model, variants, args.run, args.out)
    needed = max(batch * (context + steps) for batch, context in CASES)
    corpus = []
    for article in articles(args.data, "test"):
        corpus.extend(tokenizer.encode(article, add_special_tokens=False, verbose=False))
        corpus.append(tokenizer.eos_token_id)
        if len(corpus) >= needed:
            break
    records = []
    rng = random.Random(settings["timing_order_seed"])
    with (args.out / "timing-raw.jsonl").open("x") as raw:
        for batch, context in CASES:
            ids = torch.tensor(corpus[:batch * (context + steps)], device="cuda").reshape(batch, -1)
            # Reverse each shuffled order once to balance early/late positions across repeats.
            orders = [rng.sample(list(variants), len(variants))]
            for _ in range(settings["measured_repeats"] // 2):
                order = rng.sample(list(variants), len(variants))
                orders.extend([order, order[::-1]])
            for repeat, order in enumerate(orders, start=-1):
                for position, key in enumerate(order):
                    with decoder(model, key, variants) as patch:
                        _, times, _ = timed_replay(model, ids, context, steps, 4, patch, "cuda")
                    if repeat >= 0:
                        row = dict(batch=batch, context=context, repeat=repeat, position=position,
                                   method=key[0], rank=key[1], token_ms=times)
                        records.append(row)
                        raw.write(json.dumps(row) + "\n")
                raw.flush()
                print(f"Timing batch={batch} context={context}: {repeat + 1}/10", flush=True)
    write_csv(args.out / "timing.csv", summarize(records, variants))


if __name__ == "__main__":
    main()
