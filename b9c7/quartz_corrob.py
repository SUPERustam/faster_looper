"""Prospective native-wave draft reranking with small recurrent summaries."""
from fast import Fast, base, load, native, pref, record, report, sync, torch
from quartz_revisit import PrefixHistory

MODES = ("native_drafts", "prompt_suffix", "prior_pass", "combined", "retain_child")
CAPS = (0.25, 0.50, 1.0)
WIDTHS = (6, 4, 3)


class PromptVotes:
    def __init__(self, prompt):
        self.tail = tuple(prompt[-max(WIDTHS):])
        self.continuation = {}
        for width in WIDTHS:
            for j in range(len(prompt) - width):
                key = tuple(prompt[j:j + width])
                successor = prompt[j + width]
                if key not in self.continuation:
                    self.continuation[key] = successor
                elif self.continuation[key] != successor:
                    self.continuation[key] = -1

    def lookup(self, generated_prefix):
        history = self.tail + generated_prefix[-max(WIDTHS):]
        for width in WIDTHS:
            hint = self.continuation.get(history[-width:], -1)
            if hint >= 0:
                return hint
        return -1


def choose(logits, positions, tokens, hint, previous_winner, previous_gap, mode, cap):
    p = positions[:3]
    live = p >= 0
    winner = logits.argmax(-1)
    leaders = logits.topk(2)
    runner = torch.where(leaders.indices[:, 0] == winner, leaders.indices[:, 1], leaders.indices[:, 0])
    gap = leaders.values[:, 0].float() - leaders.values[:, 1].float()
    small = live & (gap <= cap)
    suggest_suffix = small & (runner == hint)
    suggest_prior = small & (runner == previous_winner) & (previous_gap >= gap)
    suffix = suggest_suffix & ((mode == 1) | (mode == 3))
    prior = suggest_prior & ((mode == 2) | (mode == 3))
    child_mask = ((p[:, None] + 1) == positions[None, :]) & (positions[None, :] >= 0)
    child = tokens[child_mask.long().argmax(-1)]
    child_live = live & child_mask.any(-1)
    child_score = logits.gather(-1, child[:, None]).squeeze(-1).float()
    retain = (mode == 4) & child_live & (child != winner) & ((leaders.values[:, 0].float() - child_score) <= cap)
    proposed = torch.where(suffix | prior, runner, winner)
    proposed = torch.where(retain, child, proposed)
    changed = proposed != winner
    counters = torch.stack((changed, changed & child_live & (proposed == child), suffix, prior, retain))
    return proposed, winner, gap, counters


class CorroboratedWave(Fast):
    def __init__(self, model, n):
        super().__init__(model, 1, n)
        self.mode = torch.zeros((), dtype=torch.long, device="cuda")
        self.cap = torch.zeros((), dtype=torch.float32, device="cuda")
        self.hint = torch.full((3,), -1, dtype=torch.long, device="cuda")
        self.raw_winner = torch.empty(3, dtype=torch.long, device="cuda")
        self.raw_gap = torch.empty(3, dtype=torch.float32, device="cuda")
        self.previous_winner = torch.full_like(self.raw_winner, -1)
        self.previous_gap = torch.zeros_like(self.raw_gap)
        self.counts = torch.zeros(5, 3, dtype=torch.long, device="cuda")

    def linear(self, x, w):
        y = super().linear(x, w)
        if w is self.m.lm_head.weight:
            logits = y[:3, 0]
            picked, winner, gap, counts = choose(
                logits, self.p[:, 0], self.tokens[:, 0], self.hint, self.previous_winner,
                self.previous_gap, self.mode, self.cap,
            )
            self.raw_winner.copy_(winner)
            self.raw_gap.copy_(gap)
            self.counts.add_(counts.long())
            indices = picked[:, None]
            existing = logits.gather(-1, indices)
            promoted = torch.where(counts[0, :, None], torch.full_like(existing, torch.inf), existing)
            logits.scatter_(-1, indices, promoted)
        return y

    def tick(self):
        old = self.p[:2, 0].clone()
        result = super().tick()
        successor = self.p[1:3, 0]
        carried = (successor >= 0) & (successor == old)
        self.previous_winner[1:].copy_(torch.where(carried, self.raw_winner[:2], -1))
        self.previous_gap[1:].copy_(torch.where(carried, self.raw_gap[:2], 0))
        return result

    def run_policy(self, prompt, votes, mode, cap, force):
        self.mode.fill_(mode)
        self.cap.fill_(cap)
        self.previous_winner.fill_(-1)
        self.previous_gap.zero_()
        self.counts.zero_()
        self.reset(prompt, force)
        pref.record()
        history = PrefixHistory()
        rows = [0] * 4
        host_hint = torch.empty(3, dtype=torch.long)
        for t in range(124):
            events = history.observe(self.p[:, 0].tolist(), self.tokens[:, 0].tolist())
            assert events
            host_hint.fill_(-1)
            for stage, _, prefix in events:
                rows[stage] += 1
                if stage < 3 and mode in (1, 3):
                    host_hint[stage] = votes.lookup(prefix)
            self.hint.copy_(host_hint)
            self.graph.replay()
            if self.signal.item() == 31:
                break
        assert self.signal.item() == 31
        self.ticks = t + 1
        return dict(active_rows=rows, counts=self.counts.tolist(), rewrites=history.rewrites)


def task(wave, model, name, policies, force=False):
    item = torch.load(base / "traces" / (name + ".pt"), mmap=True, weights_only=True)
    prompt = item["prompt"].cuda()
    native_ids, cache, logs = native(model, prompt, keep=True)
    assert torch.equal(native_ids, item["gen"])
    votes = PromptVotes(item["prompt"][0].tolist())
    totals = []
    for mode, cap in policies:
        stats = wave.run_policy(prompt, votes, mode, cap, force)
        parity = wave.audit(native_ids, cache, logs)
        record("policy", trace_name=name, mode=MODES[mode], cap=cap, n=wave.n, forced=force, **stats, **parity)
        print(name, MODES[mode], cap, force, parity["ticks"], stats["counts"][0],
              parity["ids_bad"], parity["logit_bad"], parity["kv_bad"], flush=True)
        assert not any(parity[k] for k in ("ids_bad", "logit_bad", "kv_bad"))
        totals.append(parity["ticks"])
    return totals


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    model = load()
    wave = CorroboratedWave(model, 8192)
    wave.capture()
    sync()
    report(phase="calibrate", step=0, of=4)
    tuning = [(0, 0.0), *((3, cap) for cap in CAPS)]
    by_cap = [0] * len(tuning)
    for j in range(4):
        by_cap = [left + right for left, right in zip(by_cap, task(wave, model, f"train{j}_0", tuning))]
        report(step=j + 1)
    best = min(range(1, len(tuning)), key=lambda i: (by_cap[i], tuning[i][1]))
    cap = tuning[best][1]
    record("frozen", cap=cap, tuning=tuning, train_ticks=by_cap)
    test = [(mode, cap if mode else 0.0) for mode in range(len(MODES))]
    report(phase="long", step=0, of=5)
    for j in range(4):
        task(wave, model, f"validation{j}_0", test)
        report(step=j + 1)
    task(wave, model, "validation0_0", test, True)
    report(step=5)
    del wave

    wave = CorroboratedWave(model, 512)
    wave.capture()
    sync()
    report(phase="short", step=0, of=9)
    names = [f"validation{j}_{k}" for j in range(4) for k in (1, 2)]
    for j, name in enumerate(names):
        task(wave, model, name, test)
        report(step=j + 1)
    task(wave, model, names[0], test, True)
    report(step=9)


if __name__ == "__main__":
    main()
