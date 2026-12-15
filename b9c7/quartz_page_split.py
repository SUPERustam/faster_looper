"""Preserve native split-KV block intervals when page capacity pads history."""
import math

from wave import flash_attn_with_kvcache, load, record, report, splits, torch
from quartz_sibling_pages import LAYERS, OFFSETS, PASSES, compare, paged, siblings

PAGES = (256, 512, 1024)
TILE = 128


def intervals(logical, physical, num_splits):
    logical_tiles = math.ceil(logical / TILE)
    capacity_tiles = math.ceil(physical / TILE)
    stride = math.ceil(capacity_tiles / num_splits)
    return tuple((start, min(start + stride, logical_tiles))
                 for start in range(0, logical_tiles, stride))


def merge_bucket(splits):
    return (splits - 1).bit_length()


def preserve_count(length, physical, native):
    wanted = intervals(length, length, native)
    candidates = [s for s in range(max(2, native), 129) if intervals(length, physical, s) == wanted]
    if not candidates:
        raise ValueError(f"No partition match: {length=} {physical=} {native=}")
    return min(candidates, key=lambda s: (merge_bucket(s) != merge_bucket(native), s - native))


def compare_layout(left, right, length, page):
    q, out, k, v = (torch.cat([a, b], dim=0) for a, b in zip(left, right))
    k, v = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    native = splits(1, length)
    assert native > 1
    physical = math.ceil(length / page) * page
    adjusted = preserve_count(length, physical, native)
    lens = torch.full((2,), length, dtype=torch.int32, device=q.device)

    def invoke(key, value, count, table=None):
        return flash_attn_with_kvcache(q, key, value, cache_seqlens=lens, block_table=table,
                                      num_splits=count, causal=True)

    (pk, ptable), (sk, stable) = paged(k, page)
    (pv, vptable), (sv, vstable) = paged(v, page)
    assert torch.equal(ptable, vptable) and torch.equal(stable, vstable)
    padded_key = pk.view(2, physical, 16, 128)
    padded_value = pv.view_as(padded_key)
    contiguous = invoke(k, v, native)
    padded_old = invoke(padded_key, padded_value, native)
    page_old = invoke(sk, sv, native, stable)
    padded_new = invoke(padded_key, padded_value, adjusted)
    private = invoke(pk, pv, adjusted, ptable)
    shared = invoke(sk, sv, adjusted, stable)
    return dict(words=q.numel(), page=page, physical=physical, native_splits=native, adjusted_splits=adjusted,
                native_intervals=intervals(length, length, native),
                unadjusted_intervals=intervals(length, physical, native),
                same_merge_bucket=merge_bucket(native) == merge_bucket(adjusted),
                contiguous_official=compare(contiguous, out),
                padded_unadjusted=compare(padded_old, out),
                paged_unadjusted=compare(page_old, out),
                padded_adjusted=compare(padded_new, out),
                private_adjusted=compare(private, out),
                shared_adjusted=compare(shared, out),
                shared_private=compare(shared, private),
                shared_pages=len(sk), private_pages=len(pk))


def sample(model, label, offset):
    n, left, right = siblings(model, label, offset)
    for page in PAGES:
        totals = dict(unadjusted=0, adjusted=0, differing_native_splits=0)
        for stage in PASSES:
            for layer in LAYERS:
                result = compare_layout(left[stage, layer], right[stage, layer], n + 1, page)
                record("split_check", trace_name=label, offset=offset, prefix=n, stage=stage, layer=layer, **result)
                totals["unadjusted"] += result["paged_unadjusted"]["differing"]
                totals["adjusted"] += result["shared_adjusted"]["differing"]
                totals["differing_native_splits"] += int(result["native_splits"] != result["adjusted_splits"])
        print(label, offset, page, totals, flush=True)


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    model = load()
    for name, suffixes in (("long", (0,)), ("short", (1, 2))):
        tasks = [(f"validation{i}_{j}", offset)
                 for i in range(4) for j in suffixes for offset in OFFSETS]
        report(phase=name, step=0, of=len(tasks))
        for index, (trace_name, offset) in enumerate(tasks):
            sample(model, trace_name, offset)
            report(step=index + 1)


if __name__ == "__main__":
    main()
