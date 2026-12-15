"""Finite train-only nonlinear search over fixed-width recurrent factor masks."""
from dataclasses import dataclass
import json

from fast import base, load, record, sync, torch
from quartz_greedy import LAYERS, differences, fit, report, score_logits, trace
from quartz_margin import SelectedFactors, official

R05 = base / "quartz-jacobian-r05"
STEPS = 4
CARDINALITY = 12


@dataclass
class Request:
    prompt: torch.Tensor
    labels: torch.Tensor
    reference: torch.Tensor
    native_margin: torch.Tensor
    prefix: object

    def activate(self, path):
        path.prompt = self.prompt
        path.prefix = self.prefix


def read_records(name):
    return [json.loads(row) for row in (R05 / (name + ".jsonl")).read_text().splitlines()]


def winner_margin(logits, labels):
    x = logits.float()
    indices = labels.to(x.device).unsqueeze(-1)
    winner = x.gather(-1, indices).squeeze(-1)
    rival = x.scatter(-1, indices, -torch.inf).amax(-1)
    return winner - rival


def request(path, model, split, j):
    prompt = trace(split, j)["prompt"].cuda()
    labels, ref = official(model, prompt)
    path.prime(prompt)
    off = path.conditional(prompt, labels, ())
    assert torch.equal(off, ref)
    return Request(prompt, labels, ref, winner_margin(ref, labels), path.prefix)


def candidate_swaps(chosen, kl_scores, seen):
    layouts = []
    remaining = set(range(LAYERS)).difference(chosen)
    for old in chosen:
        for new in remaining:
            candidate = tuple(sorted(set(chosen).difference((old,)).union((new,))))
            if candidate not in seen:
                layouts.append((candidate, kl_scores[new] - kl_scores[old], abs(old - new)))
    # Mix proposals that exchange neighboring layers with proposals favored by
    # the previous scalar profile. Objectives are always measured nonlinearly.
    by_profile = sorted(layouts, key=lambda x: (x[1], x[0]))
    by_location = sorted(layouts, key=lambda x: (x[2], x[1], x[0]))
    selected = tuple(x[0] for x in by_profile[:4])
    nearest = (x[0] for x in by_location if x[0] not in selected)
    return selected + tuple(candidate for _, candidate in zip(range(4), nearest))


def measure(path, train, layers):
    losses = []
    bad = []
    kl = []
    for req in train:
        req.activate(path)
        logits = path.conditional(req.prompt, req.labels, layers)
        actual = winner_margin(logits, req.labels)
        scale = req.native_margin.clamp_min(0.125)
        deficit = ((0.50 * req.native_margin - actual) / scale).clamp_min(0).square()
        losses.append(deficit.flatten())
        score = score_logits(logits, req.reference)
        bad.append(score["id"]["count"])
        kl.append(score["kl"])
    all_losses = torch.cat(losses)
    worst = all_losses.topk((len(all_losses) + 9) // 10).values.mean().item()
    mean_kl = sum(kl) / len(kl)
    record("search", layers=layers, bad=bad, margin_tail_loss=worst, mean_kl=mean_kl)
    return max(bad), sum(bad), worst, mean_kl


def select(path, train, seeds, profile):
    results = {layers: measure(path, train, layers) for layers in seeds.values()}
    best = min(results, key=lambda config: (results[config], config))
    report(phase="search", step=0, of=STEPS)
    for step in range(STEPS):
        candidates = candidate_swaps(best, profile, results)
        for layers in candidates:
            results[layers] = measure(path, train, layers)
        best = min(results, key=lambda config: (results[config], config))
        record("incumbent", step=step + 1, layers=best, score=results[best], total_evaluated=len(results))
        report(step=step + 1)
    return best


def check(path, req, layers):
    req.activate(path)
    path.layers = layers
    ids, _, _ = path(req.prompt)
    fixed = path.conditional(req.prompt, req.labels, layers)
    label_margin = winner_margin(fixed, req.labels)
    return dict(greedy=differences(ids, req.labels), fixed=score_logits(fixed, req.reference),
                minimum_candidate_margin=label_margin.min().item(), ids=ids.tolist())


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    seeds = {row["mode"]: tuple(row["layers"]) for row in read_records("selection")
             if row["size"] == CARDINALITY and row["mode"] in ("adverse_only", "scalar_kl")}
    assert len(seeds) == 2 and all(len(layers) == CARDINALITY for layers in seeds.values())
    interventions = read_records("interventions")
    assert len(interventions) == 4 and {row["j"] for row in interventions} == {0, 1, 2, 3}
    profile = torch.tensor([row["kl"] for row in interventions]).mean(0).tolist()
    model = load()
    path = SelectedFactors(model, fit(model))
    path.capture()
    sync()
    report(phase="prepare", step=0, of=4)
    train = []
    for j in range(4):
        train.append(request(path, model, "train", j))
        report(step=j + 1)
    chosen = select(path, train, seeds, profile)
    frozen = seeds | {"exchanged": chosen}
    record("frozen", plans=frozen)
    report(phase="audit_train", step=0, of=4)
    for j, req in enumerate(train):
        result = check(path, req, chosen)
        record("train_greedy", j=j, layers=chosen, **result)
        report(step=j + 1)
    del train, req
    report(phase="evaluate", step=0, of=4)
    for j in range(4):
        req = request(path, model, "validation", j)
        off = check(path, req, ())
        assert off["greedy"]["count"] == 0 and off["fixed"]["differing_entries"] == 0
        record("control", j=j, **off)
        for mode, layers in frozen.items():
            result = check(path, req, layers)
            record("validation", j=j, mode=mode, layers=layers, **result)
            print("greedy", j, mode, result["greedy"], "fixed", result["fixed"]["id"], flush=True)
        report(step=j + 1)


if __name__ == "__main__":
    main()
