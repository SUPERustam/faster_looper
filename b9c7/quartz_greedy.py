"""Full-model untimed greedy check of protected balanced late-pass factors."""
import sys

from fast import Fast, base, load, native, pref, record, sync, torch
from quartz_screen import (
    BULK, DIM, N, Reads, bf, block_diagonal, eig, metric_transforms,
    report, split, stacked, statistics, take_group,
)

LATE = (1, 2, 3)
RANKS = (168, 192)
LAYERS = 24


def trace(split_name, j):
    return torch.load(base / "traces" / f"{split_name}{j}_0.pt", mmap=True, weights_only=True)


def native_queries(model, x):
    captured = [[[] for _ in range(4)] for _ in range(LAYERS)]
    handles = []

    def make_hook(j):
        def query(module, args, kwargs):
            hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            if hidden.size(1) != 1:
                return
            state = module.q_proj(hidden).view(1, 1, 16, DIM).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            rotate = sys.modules[type(module).__module__].apply_rotary_pos_emb
            rotated, _ = rotate(state, state, cos, sin)
            captured[j][kwargs["current_ut"]].append(rotated[0])
        return query

    try:
        for j, layer in enumerate(model.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(make_hook(j), with_kwargs=True))
        ids, cache, _ = native(model, x)
    finally:
        for handle in handles:
            handle.remove()
    queries = [torch.stack([torch.cat(stage, dim=1) for stage in layer], dim=1) for layer in captured]
    assert all(query.shape == (16, 4, 31, DIM) for query in queries)
    return ids, cache, queries


def fit(model):
    total = None
    slots = []
    report(phase="calibrate", step=0, of=4)
    for j in range(4):
        input_trace = trace("train", j)
        prompt = input_trace["prompt"]
        assert prompt.shape == (1, N)
        ids, cache, query = native_queries(model, prompt.cuda())
        record("calibration", j=j, reference_differing_ids=int((ids != input_trace["gen"]).sum()))
        all_layers = []
        for layer in range(LAYERS):
            key = torch.stack([x[0] for x in cache.key_cache[layer::LAYERS]], dim=1)
            value = torch.stack([x[0] for x in cache.value_cache[layer::LAYERS]], dim=1)
            assert key.shape == value.shape == (16, 4, N + 31, DIM)
            layer_stats = statistics(dict(q=query[layer].float(), k=key.float(), v=value.float()))
            all_layers.append(layer_stats)
        if total is None:
            total = all_layers
        else:
            for (g0, k0, v0), (g, k, v) in zip(total, all_layers):
                for left, right in zip(g0, g):
                    left.add_(right)
                k0.add_(k)
                v0.add_(v)
        slots.append(input_trace["slots"])
        del cache, query, all_layers, layer_stats, key, value
        report(step=j + 1)
    occupancy = Reads(torch.cat(slots))
    freq = torch.tensor(occupancy.counts, device="cuda") / occupancy.active
    factors = []
    report(phase="factor", step=0, of=LAYERS)
    for j, (grams, key_metric, val_metric) in enumerate(total):
        root, inverse = metric_transforms(key_metric / 4, val_metric / 4, freq)
        axes = []
        for g, transform, undo in zip(grams, root, inverse):
            transform = transform[:, LATE]
            undo = undo[:, LATE]
            joint = block_diagonal(transform)
            _, basis = eig(joint @ take_group(g / 4, LATE) @ joint)
            basis = basis[..., :max(RANKS)].contiguous()
            axes.append((transform, basis, bf(split(basis.mT, len(LATE)) @ undo)))
        factors.append(axes)
        report(step=j + 1)
    return factors


def reconstruct(rows, axis_factors, rank):
    """Match the R03 mixed-precision calculation, then materialize BF16."""
    transform, basis, decoder = axis_factors
    x = rows.float()
    mean = bf(x.mean(-2, keepdim=True))
    coefficients = bf(stacked((x - mean) @ transform) @ basis[..., :rank])
    return (coefficients.unsqueeze(1) @ decoder[..., :rank, :] + mean).bfloat16()


class Probe(Fast):
    def __init__(self, m, factors):
        super().__init__(m, 1, N)
        self.factors = factors
        self.rank = 0
        self.probe_slots = torch.empty(4, dtype=torch.long, device="cuda")
        self.probe_drafts = torch.empty_like(self.probe_slots)

    def pack(self, cache):
        super().pack(cache)
        if self.rank:
            for layer in range(LAYERS):
                for axis in (0, 1):
                    panel = self.kv[axis, layer, 1:, 0, BULK].permute(2, 0, 1, 3)
                    panel.copy_(reconstruct(panel, self.factors[layer][axis], self.rank))

    def linear(self, x, w):
        y = super().linear(x, w)
        if w is self.m.lm_head.weight:
            self.probe_slots.copy_(self.p[:, 0])
            self.probe_drafts.copy_(y[:, 0].argmax(-1))
        return y

    def forced_drafts(self, prompt, labels):
        self.teach[:, :32].copy_(labels)
        self.reset(prompt, False)
        pref.record()
        drafts = {}
        for _ in range(124):
            self.graph.replay()
            slots = self.probe_slots.tolist()
            values = self.probe_drafts.tolist()
            for stage, (position, draft) in enumerate(zip(slots, values)):
                if 0 <= position < 31:
                    assert (stage, position) not in drafts
                    drafts[stage, position] = draft
            if self.signal.item() == 31:
                break
        assert self.signal.item() == 31 and len(drafts) == 4 * 31
        self.teach.fill_(-1)
        return [[drafts[stage, position] for position in range(31)] for stage in range(4)], self.log[:, :32].clone()


def differences(left, right):
    different = (left != right).flatten().nonzero().flatten().tolist()
    return dict(count=len(different), first=different[0] if different else None)


def score_logits(logits, ref):
    a, b = logits.float(), ref.float()
    return dict(
        id=differences(a.argmax(-1), b.argmax(-1)),
        differing_entries=int((a != b).sum()),
        max_abs=float((a - b).abs().max()),
        kl=float(torch.nn.functional.kl_div(a.flatten(0, 1).log_softmax(-1),
                                            b.flatten(0, 1).softmax(-1), reduction="batchmean")),
    )


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    model = load()
    factors = fit(model)
    path = Probe(model, factors)
    path.capture()
    sync()
    report(phase="evaluate", step=0, of=4)
    for j in range(4):
        item = trace("validation", j)
        prompt = item["prompt"].cuda()
        assert prompt.shape == (1, N)
        labels, cache, logs = native(model, prompt, keep=True)
        reference = torch.stack(logs, 1)
        margins = reference.float().topk(2).values.diff(dim=-1).neg().flatten().tolist()
        path.rank = 0
        baseline_ids, _, _ = path(prompt)
        control = path.audit(labels, cache, logs)
        del cache, logs
        baseline_drafts, baseline_forced = path.forced_drafts(prompt, labels)
        forced_control_drafts = differences(torch.tensor(baseline_drafts[3]), labels[0, 1:])
        record("control", j=j, start=item["start"], ids=labels.tolist(), margins=margins,
               trace_diff=differences(labels, item["gen"]), audit=control,
               forced=score_logits(baseline_forced, reference), forced_final_drafts=forced_control_drafts)
        for rank in RANKS:
            path.rank = rank
            ids, _, _ = path(prompt)
            ticks = path.ticks
            drafts, forced = path.forced_drafts(prompt, labels)
            stage_differences = [differences(torch.tensor(a), torch.tensor(b))
                                 for a, b in zip(drafts, baseline_drafts)]
            record("greedy", j=j, rank=rank, ids=ids.tolist(), ticks=ticks,
                   native=differences(ids, labels), disabled=differences(ids, baseline_ids),
                   forced_native=score_logits(forced, reference), forced_off=score_logits(forced, baseline_forced),
                   forced_drafts=stage_differences)
            print("greedy", j, rank, "native", differences(ids, labels),
                  "forced final", stage_differences[-1], "draft counts",
                  [value["count"] for value in stage_differences], flush=True)
        report(step=j + 1)


if __name__ == "__main__":
    main()
