"""Measure exact-verified wave work with a native-prefix proposal oracle."""
from fast import Fast, base, load, native, pref, record, report, sync, torch
from quartz_revisit import PrefixHistory

MODES = ("native_drafts", "in_flight_child", "child_or_top_two", "perfect")


def choice_masks(logits, positions, tokens, native_prefix, truth, mode):
    p = positions[:3]
    target = truth[(p + 1).clamp(0, 31)]
    eligible = (p >= 0) & native_prefix
    child = (((p[:, None] + 1) == positions[None, :])
             & (positions[None, :] >= 0) & (target[:, None] == tokens[None, :])).any(-1)
    top_two = (logits.topk(2).indices == target[:, None]).any(-1)
    change = logits.argmax(-1) != target
    use_child = eligible & change & child & (mode >= 1)
    use_sibling = eligible & change & ~child & top_two & (mode >= 2)
    use_unrestricted = eligible & change & ~child & ~top_two & (mode == 3)
    return target, torch.stack((use_child, use_sibling, use_unrestricted))


class OracleWave(Fast):
    def __init__(self, model, n):
        super().__init__(model, 1, n)
        self.oracle_mode = torch.zeros((), dtype=torch.long, device="cuda")
        self.on_native = torch.zeros(3, dtype=torch.bool, device="cuda")
        self.truth = torch.zeros(32, dtype=torch.long, device="cuda")
        self.switches = torch.zeros(3, 3, dtype=torch.long, device="cuda")

    def linear(self, x, w):
        y = super().linear(x, w)
        if w is self.m.lm_head.weight:
            logits = y[:3, 0]
            target, categories = choice_masks(logits, self.p[:, 0], self.tokens[:, 0],
                                               self.on_native, self.truth, self.oracle_mode)
            self.switches.add_(categories.long())
            indices = target[:, None]
            existing = logits.gather(-1, indices)
            promoted = torch.where(categories.any(0)[:, None], torch.full_like(existing, torch.inf), existing)
            logits.scatter_(-1, indices, promoted)
        return y

    def run_oracle(self, prompt, ids, mode, force):
        self.oracle_mode.fill_(mode)
        self.truth.copy_(ids[0])
        self.switches.zero_()
        self.reset(prompt, force)
        pref.record()
        expected = ids[0].tolist()
        history = PrefixHistory()
        canonical = [0, 0, 0]
        wave_counts = [0] * 4
        host_prefix = torch.empty(3, dtype=torch.bool)
        for t in range(124):
            positions = self.p[:, 0].tolist()
            tokens = self.tokens[:, 0].tolist()
            events = history.observe(positions, tokens)
            assert events
            host_prefix.fill_(False)
            for stage, position, prefix in events:
                wave_counts[stage] += 1
                if stage < 3 and prefix == tuple(expected[:position + 1]):
                    canonical[stage] += 1
                    host_prefix[stage] = True
            self.on_native.copy_(host_prefix)
            self.graph.replay()
            if self.signal.item() == 31:
                break
        assert self.signal.item() == 31
        self.ticks = t + 1
        return dict(canonical=canonical, active_rows=wave_counts, switches=self.switches.tolist(),
                    rewrites=history.rewrites)


def task(wave, model, name, forced=False):
    item = torch.load(base / "traces" / (name + ".pt"), mmap=True, weights_only=True)
    prompt = item["prompt"].cuda()
    native_ids, cache, logs = native(model, prompt, keep=True)
    assert torch.equal(native_ids, item["gen"])
    for mode, label in enumerate(MODES):
        stats = wave.run_oracle(prompt, native_ids, mode, forced)
        parity = wave.audit(native_ids, cache, logs)
        record("oracle", trace_name=name, mode=label, n=wave.n, forced=forced, **stats, **parity)
        print(name, label, forced, parity["ticks"], stats["switches"],
              parity["ids_bad"], parity["logit_bad"], parity["kv_bad"], flush=True)
        assert not any(parity[k] for k in ("ids_bad", "logit_bad", "kv_bad"))


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    model = load()
    wave = OracleWave(model, 8192)
    wave.capture()
    sync()
    report(phase="long", step=0, of=9)
    names = [f"{split}{j}_0" for split in ("train", "validation") for j in range(4)]
    for j, name in enumerate(names):
        task(wave, model, name)
        report(step=j + 1)
    task(wave, model, "validation0_0", forced=True)
    report(step=len(names) + 1)
    del wave

    wave = OracleWave(model, 512)
    wave.capture()
    sync()
    report(phase="short", step=0, of=9)
    names = [f"validation{j}_{k}" for j in range(4) for k in (1, 2)]
    for j, name in enumerate(names):
        task(wave, model, name)
        report(step=j + 1)
    task(wave, model, "validation0_1", forced=True)
    report(step=len(names) + 1)


if __name__ == "__main__":
    main()
