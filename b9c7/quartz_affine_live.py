"""Full-model greedy parity screen for split-local recurrent factors."""
import math

from quartz_affine import ARMS, Moments, arm_rank_cost, gram, prepare
from quartz_greedy import (
    BULK, DIM, LAYERS, N, Probe, differences, load, native, native_queries, record,
    report, score_logits, sync, torch, trace,
)
from quartz_screen import Reads, bf, block_diagonal, eig, metric_transforms, split, stacked, statistics

MODES = ("global_mean", "split_mean", "split_affine")
RANK = 184
LOW = 176


def budget(reads):
    plans = {}
    anchor = LAYERS * arm_rank_cost(reads, "global_mean", RANK)
    for mode in MODES:
        high = arm_rank_cost(reads, mode, RANK)
        low = arm_rank_cost(reads, mode, LOW)
        cut = math.ceil((LAYERS * high - anchor) / (high - low))
        assert 0 <= cut <= LAYERS
        indices = {int((j + 0.5) * LAYERS / cut) for j in range(cut)}
        plans[mode] = [LOW if j in indices else RANK for j in range(LAYERS)]
        assert sum(arm_rank_cost(reads, mode, rank) for rank in plans[mode]) <= anchor
    return plans


def fit(model, momentizer):
    sums = {}
    slots = []
    report(phase="calibrate", step=0, of=4)
    for j in range(4):
        source = trace("train", j)
        ids, cache, queries = native_queries(model, source["prompt"].cuda())
        record("calibration", j=j, reference_differing_ids=int((ids != source["gen"]).sum()))
        slots.append(source["slots"])
        for layer in range(LAYERS):
            matrices = [torch.stack([x[0] for x in xcache[layer::LAYERS]], dim=1).float()
                        for xcache in (cache.key_cache, cache.value_cache)]
            _, k_metric, v_metric = statistics(dict(q=queries[layer].float(), k=matrices[0], v=matrices[1]))
            metrics = {"key_metric": k_metric, "value_metric": v_metric}
            for mode in MODES:
                metrics[mode] = torch.stack([gram(prepare(momentizer, matrix, *ARMS[mode])[0])
                                              for matrix in matrices])
            if layer not in sums:
                sums[layer] = metrics
            else:
                for key, value in metrics.items():
                    sums[layer][key].add_(value)
        del cache, queries, matrices, metrics
        report(step=j+1)

    train_reads = Reads(torch.cat(slots))
    plans = budget(train_reads)
    freq = torch.tensor(train_reads.counts, device="cuda") / train_reads.active
    factors = []
    report(phase="factor", step=0, of=LAYERS)
    for layer in range(LAYERS):
        metrics = sums.pop(layer)
        roots, inverse = metric_transforms(metrics["key_metric"] / 4, metrics["value_metric"] / 4, freq)
        roots, inverse = [x[:, 1:] for x in roots], [x[:, 1:] for x in inverse]
        result = {}
        for mode, ranks in plans.items():
            axes = []
            rank = ranks[layer]
            for covariance, transform, undo in zip(metrics[mode], roots, inverse):
                weighted = block_diagonal(transform)
                _, basis = eig(weighted @ (covariance / 4) @ weighted)
                basis = basis[..., :rank].contiguous()
                axes.append((transform, basis, bf(split(basis.mT, 3) @ undo)))
            result[mode] = axes
        factors.append(result)
        report(step=layer+1)

    record("plan", layers=plans, budget={
        mode: sum(arm_rank_cost(train_reads, mode, r) for r in ranks) / (LAYERS * train_reads.full)
        for mode, ranks in plans.items()
    })
    return factors, plans


def reconstruct(panel, momentizer, kind, factors):
    root, basis, decoder = factors
    residual, trend = momentizer.separate(panel.float(), kind)
    coeff = bf(stacked(residual @ root) @ basis)
    return (coeff.unsqueeze(1) @ decoder + trend).bfloat16()


class LiveLocal(Probe):
    def __init__(self, model, factors, momentizer):
        super().__init__(model, factors)
        self.momentizer = momentizer
        self.mode = None

    def pack(self, cache):
        super().pack(cache)
        if self.mode is None:
            return
        kind, factor = ARMS[self.mode]
        assert factor == "shared"
        for layer, layer_factors in enumerate(self.factors):
            for axis, axes in enumerate(layer_factors[self.mode]):
                panel = self.kv[axis, layer, 1:, 0, BULK].permute(2, 0, 1, 3)
                panel.copy_(reconstruct(panel, self.momentizer, kind, axes))


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    model = load()
    momentizer = Moments(torch.device("cuda:0"))
    factors, plans = fit(model, momentizer)
    path = LiveLocal(model, factors, momentizer)
    path.capture()
    sync()
    report(phase="evaluate", step=0, of=4)
    for j in range(4):
        source = trace("validation", j)
        prompt = source["prompt"].cuda()
        assert prompt.shape == (1, N)
        labels, cache, logs = native(model, prompt, keep=True)
        reference = torch.stack(logs, 1)
        path.mode = None
        baseline_ids, _, _ = path(prompt)
        control = path.audit(labels, cache, logs)
        baseline_drafts, baseline_forced = path.forced_drafts(prompt, labels)
        forced_control = score_logits(baseline_forced, reference)
        record("control", j=j, audit=control, forced=forced_control, trace=differences(labels, source["gen"]))
        assert all(control[key] == 0 for key in ("ids_bad", "logit_bad", "kv_bad"))
        assert forced_control["differing_entries"] == 0
        del cache, logs
        reads = Reads(source["slots"])
        for mode in MODES:
            path.mode = mode
            ids, _, _ = path(prompt)
            ticks = path.ticks
            drafts, forced = path.forced_drafts(prompt, labels)
            stages = [differences(torch.tensor(a), torch.tensor(b)) for a, b in zip(drafts, baseline_drafts)]
            result = dict(
                j=j, mode=mode, native=differences(ids, labels), disabled=differences(ids, baseline_ids),
                forced=score_logits(forced, reference), stages=stages, ticks=ticks,
                price=sum(arm_rank_cost(reads, mode, r) for r in plans[mode]), full=LAYERS * reads.full,
                separate=sum(arm_rank_cost(reads, mode, r, True) for r in plans[mode]),
            )
            record("greedy", **result)
            print(f"validation{j}_0", mode, result["native"], result["forced"]["id"], stages, flush=True)
        report(step=j+1)


if __name__ == "__main__":
    main()
