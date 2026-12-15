"""Audit a rolling Ouro request with live sibling page forks and rollback."""
import math
import sys
from unittest.mock import patch

from quartz_page_split import preserve_count
from quartz_sibling_pages import bits, fork
from wave import base, flash_attn_with_kvcache, fwd, load, record, report, splits, torch

PAGE = 256
PLANES = 96
FORKS = (0, 15, 30)
COPIED_BYTES_PER_TOKEN = PLANES * 2 * 16 * 128 * 2
ARMS = ("private", "shared")


class LivePages:
    """One retained lineage and a scratch sibling across independent recurrent planes."""

    def __init__(self, source, share, max_cache_size):
        super().__init__(max_cache_size=max_cache_size)
        self.share = share
        self.length = source.get_seq_length()
        pages = math.ceil((self.length + 31) / PAGE)
        common = self.length // PAGE if share else 0
        self.live = list(range(pages))
        self.spare = self.live[:common] + list(range(pages, 2 * pages - common))
        self.kv = source.key_cache[0].new_zeros((PLANES, 2, 2 * pages - common, PAGE, 16, 128))
        for plane, (key, value) in enumerate(zip(source.key_cache, source.value_cache)):
            for kind, history in enumerate((key, value)):
                live = self.kv[plane, kind, :pages].flatten(0, 1)
                live[:self.length].copy_(history[0].transpose(0, 1))
        self.fork_bytes = 0
        self.full_page_bytes = 0
        self.extra_splits = 0
        self.logical_read_tokens = 0

    def get_seq_length(self, layer_idx=0):
        return self.length

    def begin(self, batch):
        self.block, self.offset = divmod(self.length, PAGE)
        width = self.block + 1
        table = [self.live[:width]]
        if batch == 2:
            if self.share:
                assert self.live[:self.block] == self.spare[:self.block]
                self.copy_range(self.block, self.offset)
            else:
                for block in range(self.block):
                    self.copy_range(block, PAGE)
                self.copy_range(self.block, self.offset)
            table.append(self.spare[:width])
        self.rows = tuple(row[-1] for row in table)
        device = self.kv.device
        self.table = torch.tensor(table, device=device, dtype=torch.int32)
        self.lengths = torch.full((batch,), self.length + 1, device=device, dtype=torch.int32)
        native = splits(1, self.length + 1)
        self.count = preserve_count(self.length + 1, width * PAGE, native)
        self.extra_splits += batch * (self.count - native) * PLANES
        self.logical_read_tokens += batch * (self.length + 1) * PLANES
        self.next_plane = 0

    def copy_range(self, block, count):
        if count:
            source, target = self.live[block], self.spare[block]
            assert source != target
            self.kv[:, :, target, :count].copy_(self.kv[:, :, source, :count])
            size = count * COPIED_BYTES_PER_TOKEN
            self.fork_bytes += size
            self.full_page_bytes += size if count == PAGE else 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        assert self.next_plane == layer_idx
        self.next_plane += 1
        for row, page in enumerate(self.rows):
            self.kv[layer_idx, 0, page, self.offset].copy_(key[row, :, 0])
            self.kv[layer_idx, 1, page, self.offset].copy_(value[row, :, 0])
        return key, value

    def attend(self, module, query, key, value, mask, *, dropout, scaling, sliding_window, **kwargs):
        assert mask is None and dropout == 0 and sliding_window is None
        key_cache, value_cache = self.kv[self.next_plane - 1].unbind()
        output = flash_attn_with_kvcache(
            query.transpose(1, 2), key_cache, value_cache,
            cache_seqlens=self.lengths, block_table=self.table, num_splits=self.count,
            causal=True, softmax_scale=scaling,
        )
        return output, None

    def written(self):
        assert self.next_plane == PLANES
        return torch.stack([self.kv[:, :, page, self.offset] for page in self.rows])

    def commit(self, keep):
        assert self.next_plane == PLANES and keep < len(self.rows)
        if keep:
            first = self.block if self.share else 0
            for block in range(first, self.block + 1):
                self.live[block], self.spare[block] = self.spare[block], self.live[block]
        self.length += 1

    def final_generated(self, start):
        return torch.stack([self.kv[:, :, self.live[i // PAGE], i % PAGE]
                            for i in range(start, self.length)], dim=2)


def rowwise_linear(module, x):
    if x.ndim == 3 and x.size(0) == 2:
        return torch.cat([torch.nn.functional.linear(row, module.weight, module.bias)
                          for row in x.split(1)], dim=0)
    return torch.nn.functional.linear(x, module.weight, module.bias)


def run_model(model, ids, cache=None, capture_draft=False):
    if not capture_draft:
        return fwd(model, ids, cache), None
    hidden = []

    def remember_first(module, args, output):
        if not hidden:
            hidden.append(output[:, -1].clone())

    handle = model.model.norm.register_forward_hook(remember_first)
    try:
        result = fwd(model, ids, cache)
    finally:
        handle.remove()
    return result, hidden[0]


def run_paged(model, ids, cache, capture_draft):
    official = sys.modules[type(model.model.layers[0].self_attn).__module__]
    cache.begin(ids.size(0))
    with patch.object(official, "ALL_ATTENTION_FUNCTIONS", {"flash_attention_2": cache.attend}):
        with patch.object(torch.nn.Linear, "forward", rowwise_linear):
            return run_model(model, ids, cache, capture_draft)


def proposals(model, logits, draft_hidden, step):
    primary = logits.argmax(-1, keepdim=True)
    if step not in FORKS:
        return primary, 0, -1
    draft = model.lm_head(draft_hidden)
    best = draft.argmax(-1, keepdim=True)
    second = draft.scatter(-1, best, -torch.inf).argmax(-1, keepdim=True)
    selected = torch.where(best == primary, second, best)
    rank = 1 if torch.equal(primary, best) else 2 if torch.equal(primary, second) else 3
    keep = int(step == FORKS[1])
    order = (selected, primary) if keep else (primary, selected)
    return torch.cat(order), keep, rank


def get_native_kv(cache, start):
    planes = [torch.stack((key[0, :, start:].transpose(0, 1),
                           value[0, :, start:].transpose(0, 1)))
              for key, value in zip(cache.key_cache, cache.value_cache)]
    return torch.stack(planes)


def differences(a, b):
    return int((bits(a) != bits(b)).sum().item())


def scenario(model, label):
    path = base / "traces" / (label + ".pt")
    prompt = torch.load(path, mmap=True, weights_only=True)["prompt"].cuda()
    prefix = prompt.size(-1)
    prefill, first = run_model(model, prompt, capture_draft=True)
    source = prefill.past_key_values
    cache_type = type("OuroLivePages", (LivePages, type(source)), {})
    caches = {arm: cache_type(source, arm == "shared", max_cache_size=PLANES) for arm in ARMS}
    native_cache = fork(source)
    native = prefill.logits[:, -1], first
    inputs = dict.fromkeys(ARMS, native)
    worst = {arm: (0, 0, None) for arm in ARMS}
    counts = {arm: dict(ids=0, proposals=0, logits=0, kv=0, final_kv=0) for arm in ARMS}
    ranks = []
    for step in range(31):
        ids, keep, rank = proposals(model, *native, step)
        capture = step + 1 in FORKS
        wanted, first = run_model(model, ids[keep:keep+1], fork(native_cache), capture)
        wanted_cache = wanted.past_key_values
        wanted_logits = wanted.logits[:, -1]
        wanted_kv = get_native_kv(wanted_cache, prefix + step).squeeze(2).unsqueeze(0)
        if step in FORKS:
            other = 1 - keep
            rejected, _ = run_model(model, ids[other:other+1], fork(native_cache))
            other_logits = rejected.logits[:, -1]
            other_kv = get_native_kv(rejected.past_key_values, prefix + step).squeeze(2).unsqueeze(0)
            wanted_logits = torch.cat((other_logits, wanted_logits) if keep else (wanted_logits, other_logits))
            wanted_kv = torch.cat((other_kv, wanted_kv) if keep else (wanted_kv, other_kv))
            ranks.append(rank)
            del rejected
        native_cache = wanted_cache
        native = wanted.logits[:, -1], first
        for arm, cache in caches.items():
            tokens, retained, _ = proposals(model, *inputs[arm], step)
            assert retained == keep
            result, candidate_hidden = run_paged(model, tokens, cache, capture)
            logits = result.logits[:, -1]
            logits_bad = differences(logits, wanted_logits)
            kv_bad = differences(cache.written(), wanted_kv)
            counts[arm]["ids"] += int(not torch.equal(logits[keep].argmax(), wanted_logits[keep].argmax()))
            counts[arm]["proposals"] += int((tokens != ids).sum())
            counts[arm]["logits"] += logits_bad
            counts[arm]["kv"] += kv_bad
            worst[arm] = max(worst[arm], (logits_bad, kv_bad, step), key=lambda x: x[:2])
            cache.commit(keep)
            inputs[arm] = logits[keep:keep+1], None if candidate_hidden is None else candidate_hidden[keep:keep+1]
    reference = get_native_kv(native_cache, prefix)
    for arm, cache in caches.items():
        counts[arm]["final_kv"] = differences(cache.final_generated(prefix), reference)
        counts[arm].update(fork_bytes=cache.fork_bytes, full_page_bytes=cache.full_page_bytes,
                           allocated_kv_bytes=cache.kv.numel() * cache.kv.element_size(),
                           extra_splits=cache.extra_splits,
                           logical_read_tokens=cache.logical_read_tokens, worst=worst[arm])
    record("rolling", trace=label, prefix=prefix, forks=FORKS, ranks=ranks, **counts)
    print(label, ranks, counts, flush=True)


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
