"""Group sibling queries over immutable prefix tiles and replay native verification."""
from quartz_live_pages import FORKS, PAGE, LivePages, differences, proposals, run_model, run_paged
from quartz_sibling_pages import fork
from wave import base, flash_attn_with_kvcache, load, record, report, splits, torch

MODES = {"independent_1": (False, 1), "grouped_1": (True, 1), "grouped_3": (True, 3)}


class SharedTiles(LivePages):
    def __init__(self, source, max_cache_size):
        super().__init__(source, True, max_cache_size)
        self.prefix = self.length
        assert self.prefix % PAGE == 0
        self.prefix_splits = splits(1, self.prefix + 1) - 1
        self.depth = 0

    def begin(self, batch):
        super().begin(batch)
        if self.depth:
            assert batch == 2 and self.length - self.prefix < PAGE
            self.prefix_table = self.table[:, :-1].contiguous()
            self.tail_table = self.table[:, -1:].contiguous()
            self.prefix_lengths = torch.full_like(self.lengths, self.prefix)
            self.tail_lengths = self.lengths - self.prefix

    def attend(self, module, query, key, value, mask, *, dropout, scaling, sliding_window, **kwargs):
        plane = self.next_plane - 1
        if plane >= self.depth * 24:
            return super().attend(module, query, key, value, mask, dropout=dropout,
                                  scaling=scaling, sliding_window=sliding_window, **kwargs)
        assert mask is None and dropout == 0 and sliding_window is None
        query = query.transpose(1, 2).contiguous()
        key_cache, value_cache = self.kv[plane].unbind()
        if self.grouped:
            prefix_pages = self.prefix // PAGE
            assert self.live[:prefix_pages] == list(range(prefix_pages))
            prefix, prefix_lse = flash_attn_with_kvcache(
                query.transpose(0, 1).contiguous(),
                key_cache[:prefix_pages].flatten(0, 1).unsqueeze(0),
                value_cache[:prefix_pages].flatten(0, 1).unsqueeze(0),
                cache_seqlens=self.prefix_lengths[:1], num_splits=self.prefix_splits,
                softmax_scale=scaling, return_softmax_lse=True,
            )
            prefix = prefix.transpose(0, 1)
            prefix_lse = prefix_lse[0].transpose(0, 1).unsqueeze(1)
        else:
            prefix, prefix_lse = flash_attn_with_kvcache(
                query, key_cache, value_cache, block_table=self.prefix_table,
                cache_seqlens=self.prefix_lengths, num_splits=self.prefix_splits,
                softmax_scale=scaling, return_softmax_lse=True,
            )
            prefix_lse = prefix_lse.transpose(1, 2)
        tail, tail_lse = flash_attn_with_kvcache(
            query, key_cache, value_cache, block_table=self.tail_table,
            cache_seqlens=self.tail_lengths, num_splits=1,
            softmax_scale=scaling, return_softmax_lse=True,
        )
        log_odds = (prefix_lse - tail_lse.transpose(1, 2)).unsqueeze(-1)
        output = prefix.float() * log_odds.sigmoid() + tail.float() * (-log_odds).sigmoid()
        return output.to(query.dtype), None


def audit_fork(model, cache, tokens, keep, label, step):
    results = {}
    for mode, placement in {"native": (False, 0), **MODES}.items():
        cache.grouped, cache.depth = placement
        states = []

        def remember(_, args, output):
            states.append(output[:, -1].clone())

        handle = model.model.norm.register_forward_hook(remember)
        try:
            result, _ = run_paged(model, tokens, cache, False)
        finally:
            handle.remove()
        assert len(states) == 4
        stage_logits = [torch.cat([model.lm_head(row) for row in state.split(1)])
                        for state in states[:-1]]
        results[mode] = torch.stack([*stage_logits, result.logits[:, -1]])

    scores = results["native"]
    decisions = scores.argmax(-1)
    reductions = {}
    prefix_tiles = cache.prefix // 128
    for mode, (grouped, depth) in MODES.items():
        trial = results[mode]
        delta = (trial.float() - scores.float()).abs()
        reductions[mode] = dict(
            id_bad=(trial.argmax(-1) != decisions).sum(-1).tolist(),
            chosen_bad=(trial.argmax(-1)[:, keep] != decisions[:, keep]).tolist(),
            logit_bad=[differences(current, control) for current, control in zip(trial, scores)],
            max_logit_delta=float(delta.max()),
            prefix_tiles=(2 - int(grouped)) * prefix_tiles * 24 * depth * 16,
        )
    lhs, rhs = results["independent_1"], results["grouped_1"]
    reductions["grouping_control"] = dict(
        id_bad=(lhs.argmax(-1) != rhs.argmax(-1)).sum(-1).tolist(),
        logit_bad=[differences(a, b) for a, b in zip(lhs, rhs)],
    )
    cache.depth = 0
    record("siblings", trace=label, offset=step, prefix=cache.prefix, **reductions)
    return reductions


def scenario(model, label):
    prompt = torch.load(base / "traces" / (label + ".pt"), mmap=True, weights_only=True)["prompt"].cuda()
    prefill, shallow = run_model(model, prompt, capture_draft=True)
    source = prefill.past_key_values
    cache_type = type("OuroSharedTiles", (SharedTiles, type(source)), {})
    cache = cache_type(source, max_cache_size=96)
    native_cache = fork(source)
    native_logits = prefill.logits[:, -1]
    verification = dict(ids_bad=0, logits_bad=0, kv_bad=0)
    audit = {mode: [0] * 4 for mode in (*MODES, "grouping_control")}
    for step in range(31):
        tokens, keep, _ = proposals(model, native_logits, shallow, step)
        if step in FORKS:
            comparisons = audit_fork(model, cache, tokens, keep, label, step)
            for mode, cell in comparisons.items():
                audit[mode] = [old + new for old, new in zip(audit[mode], cell["id_bad"])]
        capture = step + 1 in FORKS
        retained = tokens[keep:keep+1]
        control, shallow = run_model(model, retained, native_cache, capture)
        native_cache = control.past_key_values
        native_logits = control.logits[:, -1]
        result, _ = run_paged(model, retained, cache, False)
        checked = result.logits[:, -1]
        verification["ids_bad"] += int(not torch.equal(checked.argmax(-1), native_logits.argmax(-1)))
        verification["logits_bad"] += differences(checked, native_logits)
        cache.commit(0)
    for plane, (key, value) in enumerate(zip(native_cache.key_cache, native_cache.value_cache)):
        wanted = torch.stack((key[0, :, cache.prefix:].transpose(0, 1),
                              value[0, :, cache.prefix:].transpose(0, 1)))
        actual = cache.kv[plane, :, cache.live[cache.prefix // PAGE], :31]
        verification["kv_bad"] += differences(actual, wanted)
    record("verified", trace=label, prefix=cache.prefix, draft_differences=audit, **verification)
    print(label, audit, verification, flush=True)


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    model = load()
    assert not model.model.has_sliding_layers
    for phase, labels in (
        ("train", [f"train{i}_0" for i in range(4)]),
        ("validation", [f"validation{i}_{j}" for i in range(4) for j in range(3)]),
    ):
        report(phase=phase, step=0, of=len(labels))
        for index, label in enumerate(labels, 1):
            scenario(model, label)
            report(step=index)


if __name__ == "__main__":
    main()
