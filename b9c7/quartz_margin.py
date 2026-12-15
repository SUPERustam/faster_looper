"""Intervene on late KV at one layer, then select coherent groups by native margins."""
from fast import Fast, fwd, load, native, record, sync, torch
from quartz_greedy import (
    BULK, LAYERS, Probe, differences, fit, reconstruct, report, score_logits, trace,
)

COUNTS = (8, 12)
RANK = 168


class SelectedFactors(Probe):
    def __init__(self, model, factors):
        super().__init__(model, factors)
        self.layers = ()
        self.prefix = None
        self.prompt = None

    def prime(self, prompt):
        self.prefix = None
        self.prompt = prompt
        self.prefix = fwd(self.m, prompt)

    def reset(self, prompt, force):
        assert prompt.data_ptr() == self.prompt.data_ptr()
        z = self.prefix
        self.prepared.record()
        self.pack(z.past_key_values)
        self.p.fill_(-1)
        self.p[0].zero_()
        self.done.zero_()
        self.tokens.zero_()
        self.h.zero_()
        self.ids[:, 0] = self.tokens[0] = z.logits[:, -1].argmax(-1)
        self.tokens[0].copy_(torch.where(self.teach[:, 0] >= 0, self.teach[:, 0], self.tokens[0]))
        self.log[:, 0] = z.logits[:, -1]
        self.recover.fill_(force)

    def pack(self, cache):
        Fast.pack(self, cache)
        for layer in self.layers:
            for axis in (0, 1):
                panel = self.kv[axis, layer, 1:, 0, BULK].permute(2, 0, 1, 3)
                panel.copy_(reconstruct(panel, self.factors[layer][axis], RANK))

    def conditional(self, prompt, labels, layers):
        self.layers = layers
        self.teach[:, :32].copy_(labels)
        try:
            _, _, logits = self(prompt)
            return logits.clone()
        finally:
            self.teach.fill_(-1)


def rivals_of(reference, labels):
    return reference.float().scatter(-1, labels.unsqueeze(-1), -torch.inf).topk(8, dim=-1).indices


def margins(logits, labels, rivals):
    x = logits.float()
    return x.gather(-1, labels.unsqueeze(-1)) - x.gather(-1, rivals)


def selection_risk(base, change):
    scale = base.clamp_min(0.125)
    normalized_margin = (base + change) / scale
    loss = (0.50 - normalized_margin).clamp_min(0).square()
    size = max(1, (loss.numel() + 9) // 10)
    return (loss.flatten().topk(size).values.mean() + 0.01 * (change / scale).square().mean()).item()


def policy(base, effects, size, clipped):
    effects = effects.clamp_max(0) if clipped else effects
    current = torch.zeros_like(base)
    chosen = []
    remaining = set(range(len(effects)))
    for _ in range(size):
        best = min(remaining, key=lambda j: (selection_risk(base, current + effects[j]), j))
        current = current + effects[best]
        remaining.remove(best)
        chosen.append(best)
    return tuple(sorted(chosen))


def official(model, prompt):
    ids, cache, logs = native(model, prompt, keep=True)
    del cache
    return ids, torch.stack(logs, 1)


def interventions(path, model):
    report(phase="intervene", step=0, of=4)
    bases, effects, kls = [], [], []
    for j in range(4):
        prompt = trace("train", j)["prompt"].cuda()
        labels, reference = official(model, prompt)
        path.prime(prompt)
        off = path.conditional(prompt, labels, ())
        assert torch.equal(off, reference)
        target = labels.cuda()
        rivals = rivals_of(off, target)
        base_margin = margins(off, target, rivals)
        current, current_kl = [], []
        for layer in range(LAYERS):
            approx = path.conditional(prompt, labels, (layer,))
            current.append((margins(approx, target, rivals) - base_margin).cpu())
            current_kl.append(score_logits(approx, reference)["kl"])
        bases.append(base_margin.cpu())
        effects.append(torch.stack(current))
        kls.append(current_kl)
        record("interventions", j=j, reference_margin=base_margin.cpu().tolist(),
               signed_changes=effects[-1].tolist(), kl=current_kl)
        report(step=j + 1)
    return bases, effects, kls


def choose(bases, effects, kls):
    base = torch.cat(bases, dim=0)
    effect = torch.cat(effects, dim=1)
    scalar_kl = torch.tensor(kls).mean(0).tolist()
    ranked_kl = sorted(range(LAYERS), key=lambda j: (scalar_kl[j], j))
    result = {}
    for size in COUNTS:
        result["signed", size] = policy(base, effect, size, clipped=False)
        result["adverse_only", size] = policy(base, effect, size, clipped=True)
        result["scalar_kl", size] = tuple(sorted(ranked_kl[:size]))
    for (mode, size), levels in result.items():
        total = effect[list(levels)].sum(0)
        record("selection", mode=mode, size=size, layers=levels, train_risk=selection_risk(base, total),
               projected_margin_crossings=int(((base + total).amin(-1) < 0).sum()))
    return result


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    model = load()
    factors = fit(model)
    path = SelectedFactors(model, factors)
    path.capture()
    sync()
    bases, effects, kls = interventions(path, model)
    selected = choose(bases, effects, kls)
    report(phase="compose_train", step=0, of=4)
    for j in range(4):
        prompt = trace("train", j)["prompt"].cuda()
        labels, reference = official(model, prompt)
        path.prime(prompt)
        target = labels.cuda()
        rivals = rivals_of(reference, target)
        for (mode, size), layers in selected.items():
            conditional = path.conditional(prompt, labels, layers)
            actual = margins(conditional, target, rivals).cpu() - bases[j]
            predicted = effects[j][list(layers)].sum(0)
            record("composed_train", j=j, mode=mode, size=size, layers=layers,
                   margin_prediction_rms=float((actual - predicted).square().mean().sqrt()),
                   actual_margin_change_rms=float(actual.square().mean().sqrt()),
                   fixed=score_logits(conditional, reference))
        report(step=j + 1)
    report(phase="evaluate", step=0, of=4)
    for j in range(4):
        item = trace("validation", j)
        prompt = item["prompt"].cuda()
        labels, reference = official(model, prompt)
        path.prime(prompt)
        path.layers = ()
        off_ids, _, off_logits = path(prompt)
        control = score_logits(off_logits, reference)
        assert torch.equal(off_ids, labels) and control["differing_entries"] == 0
        record("control", j=j, start=item["start"], ids=labels.tolist(), audit=control)
        for (mode, size), layers in selected.items():
            path.layers = layers
            ids, _, _ = path(prompt)
            fixed = path.conditional(prompt, labels, layers)
            greedy = differences(ids, labels)
            exact_prefix = score_logits(fixed, reference)
            record("greedy", j=j, mode=mode, size=size, layers=layers, ids=ids.tolist(),
                   native=greedy, off=differences(ids, off_ids), fixed=exact_prefix)
            print("greedy", j, mode, size, greedy, "forced", exact_prefix["id"], flush=True)
        report(step=j + 1)


if __name__ == "__main__":
    main()
