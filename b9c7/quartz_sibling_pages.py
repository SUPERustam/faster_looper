"""Audit exact native sibling attention with common physical prefix pages."""
import sys

from wave import base, flash_attn_with_kvcache, fwd, load, record, report, splits, torch

PAGE = 256
LAYERS = (0, 7, 15, 23)
OFFSETS = (0, 15)
PASSES = range(4)


def fork(cache):
    child = type(cache)(max_cache_size=cache.max_cache_size)
    child.key_cache = cache.key_cache.copy()
    child.value_cache = cache.value_cache.copy()
    child._seen_tokens = cache._seen_tokens
    return child


def branch(model, cache, token):
    queries = {}
    outputs = {}
    current = {}
    hooks = []

    def make_input(j):
        def read(module, args, kwargs):
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            cos, sin = kwargs["position_embeddings"]
            stage = kwargs["current_ut"]
            query = module.q_proj(x).view(1, 1, 16, 128).transpose(1, 2)
            rotate = sys.modules[type(module).__module__].apply_rotary_pos_emb
            query, _ = rotate(query, query, cos, sin)
            current[j] = stage
            queries[stage, j] = query.transpose(1, 2).contiguous()
        return read

    def make_output(j):
        def read(_, args):
            outputs[current[j], j] = args[0].reshape(1, 1, 16, 128).contiguous()
        return read

    try:
        for j in LAYERS:
            layer = model.model.layers[j].self_attn
            hooks.append(layer.register_forward_pre_hook(make_input(j), with_kwargs=True))
            hooks.append(layer.o_proj.register_forward_pre_hook(make_output(j)))
        result = fwd(model, token, fork(cache))
    finally:
        for handle in hooks:
            handle.remove()
    child = result.past_key_values
    cells = {}
    for stage in PASSES:
        for j in LAYERS:
            i = stage * 24 + j
            cells[stage, j] = queries[stage, j], outputs[stage, j], child.key_cache[i], child.value_cache[i]
    return cells


def bits(x):
    return x.view(torch.int16)


def paged(tensor, page=PAGE):
    """Build two equal logical histories with shared or private prefix pages."""
    b, length, heads, dim = tensor.shape
    assert b == 2 and length > 1
    common = (length - 1) // page
    per_branch = (length + page - 1) // page
    tail_pages = per_branch - common
    padded = torch.zeros((2, per_branch * page, heads, dim), dtype=tensor.dtype, device=tensor.device)
    padded[:, :length].copy_(tensor)
    pages = padded.view(2, per_branch, page, heads, dim)
    assert torch.equal(bits(pages[0, :common]), bits(pages[1, :common]))
    private = pages.flatten(0, 1)
    private_table = torch.arange(2 * per_branch, dtype=torch.int32, device=tensor.device).view(2, per_branch)
    shared = torch.cat((pages[0, :common], pages[:, common:].flatten(0, 1)))
    prefix = torch.arange(common, dtype=torch.int32, device=tensor.device).expand(2, -1)
    tail = torch.arange(common, common + 2 * tail_pages, dtype=torch.int32,
                        device=tensor.device).view(2, tail_pages)
    shared_table = torch.cat((prefix, tail), dim=-1)
    restored = shared[shared_table].flatten(1, 2)[:, :length]
    assert torch.equal(bits(restored), bits(tensor))
    return (private, private_table), (shared, shared_table)


def compare(a, b):
    return dict(words=a.numel(), differing=int((bits(a) != bits(b)).sum()),
                max_abs=float((a.float()-b.float()).abs().max()))


def audit_cell(left, right, length):
    q, out, k, v = (torch.cat([a, b], dim=0) for a, b in zip(left, right))
    k, v = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    assert k.size(1) == v.size(1) == length
    split_count = splits(1, length)
    lengths = torch.full((2,), length, dtype=torch.int32, device=q.device)

    def attention(q_, key, value, lens, table=None):
        return flash_attn_with_kvcache(q_, key, value, cache_seqlens=lens, block_table=table,
                                      num_splits=split_count, causal=True)

    single = torch.cat([attention(q[i:i+1], k[i:i+1], v[i:i+1], lengths[i:i+1]) for i in range(2)])
    contiguous = attention(q, k, v, lengths)
    (pk, ptable), (sk, stable) = paged(k)
    (pv, vptable), (sv, vstable) = paged(v)
    assert torch.equal(ptable, vptable) and torch.equal(stable, vstable)
    private = attention(q, pk, pv, lengths, ptable)
    shared = attention(q, sk, sv, lengths, stable)
    return dict(splits=split_count, single_official=compare(single, out),
                contiguous_single=compare(contiguous, single),
                private_contiguous=compare(private, contiguous),
                shared_private=compare(shared, private),
                shared_official=compare(shared, out),
                shared_pages=len(sk), private_pages=len(pk),
                physical_bytes_per_page=PAGE * 16 * 128 * 2 * 2)


def siblings(model, label, offset):
    example = torch.load(base / "traces" / (label + ".pt"), mmap=True, weights_only=True)
    prompt = example["prompt"]
    if offset:
        prompt = torch.cat((prompt, example["gen"][:, :offset]), dim=1)
    prefill = fwd(model, prompt.cuda())
    native_logits = prefill.logits[:, -1]
    first = native_logits.argmax(-1, keepdim=True)
    runner = native_logits.clone().scatter_(-1, first, -torch.inf).argmax(-1, keepdim=True)
    assert int(first.item()) != int(runner.item())
    cache = prefill.past_key_values
    prefix_length = prompt.size(-1)
    left = branch(model, cache, first)
    right = branch(model, cache, runner)
    assert cache.get_seq_length() == prefix_length
    return prefix_length, left, right


def scenario(model, label, offset):
    prefix_length, left, right = siblings(model, label, offset)
    totals = {}
    for stage in PASSES:
        for j in LAYERS:
            stats = audit_cell(left[stage, j], right[stage, j], prefix_length + 1)
            record("attention", trace_name=label, offset=offset, prefix=prefix_length,
                   stage=stage, layer=j, **stats)
            for name in ("single_official", "contiguous_single", "private_contiguous", "shared_private", "shared_official"):
                totals[name] = totals.get(name, 0) + stats[name]["differing"]
    print(label, offset, totals, flush=True)


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    model = load()
    for name, suffixes in (("long", (0,)), ("short", (1, 2))):
        tasks = [(f"validation{i}_{j}", offset)
                 for i in range(4) for j in suffixes for offset in OFFSETS]
        report(phase=name, step=0, of=len(tasks))
        for index, (trace_name, offset) in enumerate(tasks):
            scenario(model, trace_name, offset)
            report(step=index + 1)


if __name__ == "__main__":
    main()
