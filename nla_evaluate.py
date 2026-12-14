"""Measure the cached method, controls, GPU ceiling and final-token task accuracy."""
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import median

import numpy as np
import torch

from data import articles
from forward_benchmark import CASES
from method_loops import local_analysis
from method_subspace import save_csv
from nla_fit import TOLERANCES
from nla_runtime import make_factors, pack_model, variant
from ouro import DecodeIntervention, forward, load_model
from pilot import open_run, prefill, timed_replay

LAMBADA_SHA = "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"


def useful_ranks(out):
    rows = []
    for layer in range(24):
        with (out / f"sites-{layer:02}.csv").open() as handle:
            rows.extend(csv.DictReader(handle))
    choices = {}
    groups = {}
    for row in rows:
        key = (int(row["layer"]), int(row["pass_no"]), row["method"], row["solver"], row["split"])
        groups.setdefault(key, []).append((int(row["rank"]), float(row["relative_rms"])))
    for (layer, p, method, solver, split), pairs in groups.items():
        for tolerance in TOLERANCES:
            choices[layer, p, method, solver, split, tolerance] = min(
                (r for r, err in pairs if err <= tolerance), default=None)
    save_csv(out / "useful-rank.csv", [
        dict(layer=k[0], pass_no=k[1], method=k[2], solver=k[3], split=k[4], tolerance=k[5], rank=v)
        for k, v in choices.items()])
    return {(layer, p): choices[layer, p, "anchored", "output_power4", "validation", .25] or 0
            for layer in range(24) for p in (2, 3, 4)}


def variants(adaptive, int4, extra_ranks=False):
    if extra_ranks:
        return [("native", "native", "", (), 0)] + [
            (f"{method}_r{rank}", method, "output_power4", (4,), rank)
            for rank in (64, 128, 256, 512) for method in ("direct", "cached")]
    configs = [("native", "native", "", (), 0)]
    if not int4:
        configs += [(f"dense_depth{d}", "depth", "", (), d) for d in (2, 3)]
    configs.append(("anchor_only", "anchor", "", (4,), 0))
    for rank in (32, 1024):
        for method in ("direct", "cached"):
            configs.append((f"{method}_r{rank}", method, "output_power4", (4,), rank))
        if not int4:
            configs.extend([(f"delta_r{rank}", "delta", "output_power4", (4,), rank),
                            (f"input_cached_r{rank}", "cached", "input_power4", (4,), rank)])
    if not int4:
        configs += [("cached_p234_r32", "cached", "output_power4", (2, 3, 4), 32),
                    ("cached_p234_adaptive", "cached", "output_power4", (2, 3, 4), adaptive)]
    return configs


def lambada_items(path, tokenizer):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != LAMBADA_SHA:
        raise ValueError("Unexpected LAMBADA test file")
    lines = payload.splitlines()
    items = []
    for i in sorted(random.Random(13).sample(range(len(lines)), 64)):
        text = json.loads(lines[i])["text"].rstrip()
        prefix, _ = text.rsplit(" ", 1)
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        full = tokenizer.encode(text, add_special_tokens=False)
        if full[:len(prefix_ids)] != prefix_ids or len(full) <= len(prefix_ids):
            raise ValueError(f"Unaligned LAMBADA target at article {i}")
        items.append((i, torch.tensor([full], device="cuda"), len(prefix_ids)))
    return items


def predict(model, ids, context, steps, depth, patch):
    cache = prefill(model, ids[:, :context], depth)
    logits = []
    for t in range(context, context + steps):
        token = ids[:, t:t+1]
        output = patch.decode(token, cache) if patch else forward(model, token, cache, readout_depth=depth)
        logits.append(output.logits[:, -1].float())
    return torch.stack(logits, dim=1)


class ProfileDecode(DecodeIntervention):
    def mlp_forward(self, layer, mlp, x, pass_number, anchors):
        if pass_number == 4:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            gate, up = mlp.gate_proj(x), mlp.up_proj(x)
            end.record()
            self.spans.append((start, end))
            return self.down(mlp, gate, up)
        return mlp(x)


def ceiling(model, ids, context):
    steps = 8
    for _ in range(2):
        _, wall, _ = timed_replay(model, ids, context, steps, 4, None, "cuda")
    with ProfileDecode(model, range(24), "profile", (4,)) as decoder:
        decoder.spans = []
        cache = prefill(model, ids[:, :context])
        for t in range(context, context + steps):
            decoder.decode(ids[:, t:t+1], cache)
        torch.cuda.synchronize()
        if len(decoder.spans) != steps * 24:
            raise RuntimeError("Incorrect eligible-site count")
        span_ms = sum(s.elapsed_time(e) for s, e in decoder.spans) / steps
    total = sum(wall) / len(wall)
    return dict(native_ms=total, event_span_ms=span_ms,
                span_share_pct=100*span_ms/total, half_span_saving_pct=50*span_ms/total)


def score_variants(model, args, engine, configs, bank, items):
    meta = open_run(args.run)
    prompts = json.loads((args.run / "prompts.json").read_text())["test"]
    context, steps = meta["context"], meta["steps"]
    refs = []
    for i in range(0, len(prompts), 8):
        ids = torch.tensor([r["ids"] for r in prompts[i:i+8]], device="cuda")
        refs.append(predict(model, ids, context, steps, 4, None).cpu())
    per_article, task, quality = [], [], []
    for spec in configs:
        name = spec[0]
        with variant(model, spec, bank) as (depth, patch):
            for i in range(0, len(prompts), 8):
                ids = torch.tensor([r["ids"] for r in prompts[i:i+8]], device="cuda")
                targets = ids[:, context+1:context+steps+1]
                logits = predict(model, ids, context, steps, depth, patch)
                logp = logits.log_softmax(-1)
                ref = refs[i//8].cuda().log_softmax(-1)
                kl = (ref.exp() * (ref-logp)).sum(-1)
                nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                match = logits.argmax(-1)
                for j, prompt in enumerate(prompts[i:i+8]):
                    per_article.append(dict(name=name, article=prompt["article_sha256"], tokens=steps,
                                            nll=nll[j].double().sum().item(), kl=kl[j].double().sum().item(),
                                            correct=(match[j] == targets[j]).sum().item(),
                                            agree=(match[j] == ref[j].argmax(-1)).sum().item()))
            for i, ids, boundary in items:
                length = ids.shape[1] - boundary
                logits = predict(model, ids, boundary-1, length, depth, patch)
                exact = torch.equal(logits.argmax(-1), ids[:, boundary:])
                task.append(dict(name=name, item=i, target_tokens=length, exact=int(exact)))
        group = [r for r in per_article if r["name"] == name]
        n = sum(r["tokens"] for r in group)
        quality.append(dict(name=name, tokens=n, perplexity=math.exp(sum(r["nll"] for r in group)/n),
                            accuracy=sum(r["correct"] for r in group)/n,
                            kl_from_engine_dense=sum(r["kl"] for r in group)/n,
                            top1_agreement=sum(r["agree"] for r in group)/n,
                            lambada_exact=sum(r["exact"] for r in task if r["name"] == name)/len(items),
                            lambada_items=len(items)))
        print(engine, name, quality[-1]["perplexity"], flush=True)
    save_csv(args.out / f"{engine}-articles.csv", per_article)
    save_csv(args.out / f"{engine}-lambada.csv", task)
    save_csv(args.out / f"{engine}-quality.csv", quality)


def evaluate(model, tokenizer, args, engine, weights, adaptive, corpus, items):
    configs = variants(adaptive, engine == "int4", args.extra_ranks)
    bank, parity = make_factors(model, args.bases, configs, weights)
    if not (args.out / f"{engine}-quality.csv").is_file():
        score_variants(model, args, engine, configs, bank, items)
    raw, timings, profiles = [], [], []
    rng = random.Random(13)
    for batch, ctx in CASES:
        count = 16
        ids = torch.tensor(corpus[:batch*(ctx+count)], device="cuda").reshape(batch,-1)
        profiles.append(dict(batch=batch, context=ctx, **ceiling(model, ids, ctx)))
        orders = [rng.sample(configs, len(configs))]
        for _ in range(3):
            order = rng.sample(configs, len(configs))
            orders.extend([order, order[::-1]])
        for repeat, ordering in enumerate(orders, -1):
            for pos, spec in enumerate(ordering):
                with variant(model, spec, bank) as (depth, patch):
                    pre, times, peak = timed_replay(model, ids, ctx, count, depth, patch, "cuda")
                if repeat >= 0:
                    raw.append(dict(name=spec[0], batch=batch, context=ctx, repeat=repeat, position=pos,
                                    prefill_ms=pre, token_ms=times, peak_allocated_mib=peak))
            print(engine, batch, ctx, "timing", repeat+1, "/6", flush=True)
        base = {r["repeat"]: median(r["token_ms"]) for r in raw if r["name"]=="native"
                and r["batch"]==batch and r["context"]==ctx}
        for spec in configs:
            group = [r for r in raw if r["name"]==spec[0] and r["batch"]==batch and r["context"]==ctx]
            perc = [100*(median(r["token_ms"])/base[r["repeat"]]-1) for r in group]
            draws = np.median(np.random.default_rng(42).choice(perc,(10000,len(perc))),axis=1)
            lo,hi = np.quantile(draws,[.025,.975])
            timings.append(dict(name=spec[0], batch=batch, context=ctx,
                                median_ms=median(t for r in group for t in r["token_ms"]),
                                vs_dense_pct=median(perc), ci_low=lo, ci_high=hi,
                                peak_allocated_mib=max(r["peak_allocated_mib"] for r in group)))
        save_csv(args.out / f"{engine}-timing.csv", timings)
        save_csv(args.out / f"{engine}-ceiling.csv", profiles)
        (args.out / f"{engine}-raw.json").write_text(json.dumps(raw))
    (args.out / f"{engine}-parity.json").write_text(json.dumps(dict(max_fp32_relative_error=parity)))


@torch.inference_mode()
def run(args):
    adaptive = useful_ranks(args.out)
    model, tokenizer = load_model(args.model, "cuda", torch.bfloat16)
    items = lambada_items(args.lambada, tokenizer)
    corpus = []
    for article in articles(args.data, "test"):
        corpus.extend(tokenizer.encode(article, add_special_tokens=False, verbose=False))
        corpus.append(tokenizer.eos_token_id)
        if len(corpus) >= max(batch*(ctx+16) for batch,ctx in CASES):
            break
    for engine in (("bf16-extra",) if args.extra_ranks else ("bf16","int4")):
        if (args.out/f"{engine}-parity.json").exists():
            continue
        weights = None
        if engine == "int4":
            weights, info = pack_model(model)
            (args.out/"int4-backend.json").write_text(json.dumps(info, indent=2))
        evaluate(model, tokenizer, args, engine, weights, adaptive, corpus, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/tmp/Ouro-1.4B"))
    for name in ("run","out","bases","data","lambada"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--extra-ranks", action="store_true",
                        help="Measure the intermediate BF16 ranks against their own native baseline")
    opts = parser.parse_args()
    torch.manual_seed(13)
    torch.set_float32_matmul_precision("highest")
    run(opts)
    if not opts.extra_ranks and not (opts.out/"jacobian.csv").exists():
        local_analysis(opts.run,opts.out)
