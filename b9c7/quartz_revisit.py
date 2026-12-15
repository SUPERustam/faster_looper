"""Audit exact recurrent state revisits after speculative branch replacement."""
from collections import Counter

from fast import Fast, base, load, native, pref, record, report, sync, torch


class PrefixHistory:
    def __init__(self):
        self.tokens = []
        self.rewrites = 0

    def observe(self, positions, tokens):
        active = sorted((p, i, tokens[i]) for i, p in enumerate(positions) if p >= 0)
        assert len({p for p, _, _ in active}) == len(active)
        for pos, _, token in active:
            if pos < len(self.tokens) and self.tokens[pos] != token:
                del self.tokens[pos:]
                self.rewrites += 1
            if pos == len(self.tokens):
                self.tokens.append(token)
            assert pos < len(self.tokens) and self.tokens[pos] == token
        return [(stage, pos, tuple(self.tokens[:pos + 1])) for pos, stage, _ in active]


class VisitProbe(Fast):
    def __init__(self, model, n):
        super().__init__(model, 1, n)
        self.hidden_probe = torch.empty((4, 2048), device="cuda", dtype=model.dtype)
        self.logit_probe = torch.empty((4, 49152), device="cuda", dtype=model.dtype)

    def linear(self, x, w):
        y = super().linear(x, w)
        if w is self.m.lm_head.weight:
            self.hidden_probe.copy_(x[:, 0])
            self.logit_probe.copy_(y[:, 0])
        return y

    def snapshot(self, stage, position):
        kv = self.kv[:, :, stage, 0, self.n + position]
        values = (kv, self.hidden_probe[stage], self.logit_probe[stage])
        return tuple(v.contiguous().view(torch.int16).cpu().numpy().tobytes() for v in values)

    def audit_visits(self, prompt, force):
        self.reset(prompt, force)
        pref.record()
        history = PrefixHistory()
        seen = {}
        counts = Counter()
        repeats = []
        live_slots = []
        stage_checks = [0] * 4
        stage_hits = [0] * 4
        stage_repeated_positions = [0] * 4
        visited_positions = set()
        for tick in range(124):
            positions = self.p[:, 0].tolist()
            tokens = self.tokens[:, 0].tolist()
            events = history.observe(positions, tokens)
            assert events
            live_slots.append(positions)
            self.graph.replay()
            hits = 0
            for stage, position, prefix in events:
                stage_checks[stage] += 1
                position_key = stage, position
                if position_key in visited_positions:
                    stage_repeated_positions[stage] += 1
                visited_positions.add(position_key)
                state_key = stage, prefix
                current = self.snapshot(stage, position)
                if state_key in seen:
                    first_tick, first = seen[state_key]
                    identical = [left == right for left, right in zip(first, current)]
                    counts["revisits"] += 1
                    if all(identical):
                        hits += 1
                        stage_hits[stage] += 1
                    repeats.append(dict(stage=stage, position=position, first_tick=first_tick, tick=tick,
                                        kv=identical[0], hidden=identical[1], logits=identical[2]))
                else:
                    seen[state_key] = tick, current
            counts["whole_hits"] += int(hits == len(events))
            counts["partial_ticks"] += int(0 < hits < len(events))
            if self.signal.item() == 31:
                break
        assert self.signal.item() == 31
        self.ticks = tick + 1
        return dict(ticks=self.ticks, active_stage_work=stage_checks, duplicate_positions=stage_repeated_positions,
                    exact_revisits=stage_hits, revisits=counts["revisits"],
                    whole_hit_ticks=counts["whole_hits"], partial_hit_ticks=counts["partial_ticks"],
                    prefix_rewrites=history.rewrites, repeats=repeats, observed_slots=live_slots,
                    possible_storage_bytes=sum(len(blob) for _, value in seen.values() for blob in value))


def task(path, model, name, force=False):
    item = torch.load(base / "traces" / (name + ".pt"), mmap=True, weights_only=True)
    prompt = item["prompt"].cuda()
    native_ids, cache, logs = native(model, prompt, keep=True)
    result = path.audit_visits(prompt, force)
    observed = torch.tensor(result.pop("observed_slots"))
    result["same_schedule_as_trace"] = torch.equal(observed, item["slots"])
    result["native_audit"] = path.audit(native_ids, cache, logs)
    assert all(result["native_audit"][key] == 0 for key in ("ids_bad", "logit_bad", "kv_bad"))
    record("revisit", trace_name=name, force=force, n=path.n, **result)
    print(name, force, "ticks", result["ticks"], "exact_revisits", result["exact_revisits"],
          "same_position", result["duplicate_positions"], "whole", result["whole_hit_ticks"], flush=True)


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    model = load()
    for n, suffixes in ((8192, (0,)), (512, (1, 2))):
        path = VisitProbe(model, n)
        path.capture()
        sync()
        names = [f"validation{j}_{k}" for j in range(4) for k in suffixes]
        report(phase=f"audit_{n}", step=0, of=len(names) + 1)
        for index, name in enumerate(names):
            task(path, model, name)
            report(step=index + 1)
        task(path, model, names[0], force=True)
        report(step=len(names) + 1)
        del path


if __name__ == "__main__":
    main()
