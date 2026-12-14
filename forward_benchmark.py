"""Compare dense Ouro decoding with an anchored low-rank correction on pass four."""
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import median

import numpy as np
import torch

from data import articles
from ouro import DecodeIntervention, load_model
from pilot import logits_replay, timed_replay

MODES = ("dense", "anchored")
CASES = ((1, 512), (1, 8192), (4, 512))


def arm(model, mode, factors, rank):
    return DecodeIntervention(model, range(len(model.model.layers)), mode, (4,), rank, factors)


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parity(model, factors, run, device, rank):
    articles_test = json.loads((run / "prompts.json").read_text())["test"]
    meta = json.loads((run / "traces.json").read_text())
    context, steps = meta["context"], meta["steps"]
    result = {mode: dict(tokens=0, nll_sum=0.) for mode in MODES}
    result["dense"]["max_abs_vs_native"] = 0.
    for start in range(0, len(articles_test), 8):
        ids = torch.tensor([a["ids"] for a in articles_test[start:start+8]], device=device)
        target = ids[:, context+1:context+steps+1]
        reference = logits_replay(model, ids, context, steps)
        for mode in MODES:
            with arm(model, mode, factors, rank) as patch:
                logits = logits_replay(model, ids, context, steps, patch)
            if mode == "dense":
                diff = (logits - reference).abs().max().item()
                if diff != 0:
                    raise RuntimeError(f"Dense logits differed from native Ouro by {diff}")
            nll = -logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).sum(dtype=torch.float64)
            result[mode]["nll_sum"] += nll.item()
            result[mode]["tokens"] += target.numel()
    for rec in result.values():
        rec["perplexity"] = float(np.exp(rec["nll_sum"] / rec["tokens"]))
    return result


def summarize(records):
    rows = []
    rng = np.random.default_rng(42)
    for batch, context in CASES:
        case = [r for r in records if (r["batch"], r["context"]) == (batch, context)]
        for mode in MODES:
            group = [r for r in case if r["mode"] == mode]
            times = np.concatenate([r["token_ms"] for r in group])
            summary = dict(batch=batch, context=context, mode=mode, median_ms=median(times),
                           p95_ms=float(np.quantile(times, .95)))
            keys = ("vs_dense_pct", "vs_dense_ci_low", "vs_dense_ci_high")
            summary.update(dict.fromkeys(keys))
            if mode == "anchored":
                refs = {r["repeat"]: median(r["token_ms"]) for r in case if r["mode"] == "dense"}
                ratios = [100 * (median(r["token_ms"]) / refs[r["repeat"]] - 1) for r in group]
                bootstrap = np.median(rng.choice(ratios, (10000, len(ratios))), axis=1)
                summary.update(zip(keys, (median(ratios), *np.quantile(bootstrap, [.025, .975]))))
            rows.append(summary)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/tmp/Ouro-1.4B"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fit-name", default="weighted-forward")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rank < 1:
        parser.error("--rank must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    model, tokenizer = load_model(args.model, "cuda:0", torch.bfloat16)
    factors = {}
    for layer in range(24):
        saved = torch.load(args.run / args.fit_name / f"{layer:02}.pt", map_location="cpu", weights_only=True)
        left, right = saved["anchored"]
        if min(left.shape[1], right.shape[0]) < args.rank:
            raise ValueError(f"Layer {layer} has fewer than {args.rank} fitted directions")
        factors[layer] = (left[:, :args.rank].to("cuda", torch.bfloat16).contiguous(),
                          right[:args.rank].to("cuda", torch.bfloat16).contiguous())
    checked = parity(model, factors, args.run, "cuda", args.rank)
    (args.out / "parity.json").write_text(json.dumps(checked, indent=2))
    print("Dense logits matched native Ouro on all held-out tokens", flush=True)

    steps = 32
    corpus = []
    for article in articles(args.data, "test"):
        corpus.extend(tokenizer.encode(article, add_special_tokens=False, verbose=False))
        corpus.append(tokenizer.eos_token_id)
        if len(corpus) >= max(batch*(context+steps) for batch,context in CASES):
            break
    records = []
    rng = random.Random(7)
    for batch, context in CASES:
        ids = torch.tensor(corpus[:batch*(context+steps)], device="cuda").reshape(batch,-1)
        order = list(MODES)
        rng.shuffle(order)
        repeats = [order]
        # Each mode goes first in five of the ten measured pairs.
        balanced = [order, order[::-1]] * 5
        rng.shuffle(balanced)
        repeats.extend(balanced)
        for repeat, ordering in enumerate(repeats, start=-1):
            for position, mode in enumerate(ordering):
                with arm(model, mode, factors, args.rank) as patch:
                    _, times, _ = timed_replay(model, ids, context, steps, 4, patch, "cuda")
                if repeat >= 0:
                    records.append(dict(batch=batch, context=context, repeat=repeat, position=position,
                                        mode=mode, token_ms=times))
            if repeat in (0, 4, 9):
                print(f"batch={batch} context={context} completed repeat {repeat+1}/10", flush=True)
    (args.out / "timing-raw.json").write_text(json.dumps(dict(
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), dtype="bf16", attention="sdpa",
        passes=4, corrected_pass=4, rank=args.rank, layers=24, measures=records), indent=2))
    write_csv(args.out / "timing.csv", summarize(records))


if __name__ == "__main__":
    main()
