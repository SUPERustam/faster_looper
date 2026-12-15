"""Audit exact reuse of the drafter’s native first pass."""
import json
import os

import torch

from common import base, load, native, out, record, report
from fast import Fast
from prism_greedy import NativePrefillPanel, trace
from prism_verifier import PacketVerifier, compare, official_generated_kv


class FactorFreeDraft(Fast):
    commit_stage = 2


class PackedDraft(NativePrefillPanel):
    commit_stage = 2


class LiveSelectorDraft(PackedDraft):
    score_stop = 3


class LivePairDraft(LiveSelectorDraft):
    def __init__(self, model, batch, length, activity):
        super().__init__(model, batch, length, activity)
        basis = trace(base / "fit" / "basis.pt")
        weights = live_pair_weights(basis["g"]).to(self.w.device)
        self.w.zero_()
        self.w[..., 1:3].copy_(weights)
        self.qw = self.w[:, 0].transpose(1, 2).contiguous()[:, None, :, :, None]


def live_pair_weights(gram):
    # The Gram axes are [K/V, layer, head, pass, pass]. Only stages 2 and 3 consume the panel.
    _, eigenvectors = torch.linalg.eigh(gram[..., 1:3, 1:3])
    weight = eigenvectors[..., -1].float()
    sign = torch.where(weight.sum(dim=-1, keepdim=True) < 0, -1, 1)
    return (weight * sign).transpose(0, 1)


class CompactDraft(LivePairDraft):
    guard_idle_shared = True
    common_query_layout = "sequence"


def restart_from_native(drafter, verifier, position, native_ids):
    """Replace the generated KV history of all live draft passes."""
    depth = drafter.commit_stage + 1
    source = verifier.generated_kv(position)
    if drafter.late:
        drafter.first[:, :, :, drafter.n:drafter.n + position].copy_(source[:, :, 0])
        drafter.kv[:, :, 1:depth, :, drafter.used:drafter.used + position].copy_(source[:, :, 1:depth])
    else:
        drafter.kv[:, :, :depth, :, drafter.n:drafter.n + position].copy_(source[:, :, :depth])
    token = native_ids[:, position]
    drafter.first_tokens[:position].copy_(native_ids[0, :position])
    drafter.first_extent.fill_(position)
    drafter.p.fill_(-1)
    drafter.p[0].fill_(position)
    drafter.tokens.zero_()
    drafter.tokens[0].copy_(token.flatten())
    drafter.h.zero_()
    drafter.ids[:, position].copy_(token.flatten())
    drafter.done.zero_()
    drafter.recover.zero_()
    # Each copied word contributes one source read and one destination write.
    return 2 * source[:, :, :depth].numel() * source.element_size()


def first_pass_bundle(drafter, committed, candidate, start):
    """Reuse only when the exact token prefix is identical for every input row."""
    stop = start + candidate.shape[1] - 1
    if int(drafter.first_extent.item()) < stop:
        return None
    expected = torch.cat((*committed, candidate[:, 1:-1]), dim=1)
    assert expected.shape == (1, stop)
    if not torch.equal(drafter.first_tokens[:stop], expected[0]):
        return None
    prefix_rows = slice(drafter.n + start, drafter.n + stop)
    source_kv = drafter.first if drafter.late else drafter.kv[:, :, 0]
    return drafter.first_hidden[start:stop].unsqueeze(0), source_kv[:, :, :, prefix_rows]


def verified_request(drafter, verifier, prompt, permit_reuse, force_id=None):
    prefill = drafter.reset(prompt, False)
    drafter.first_extent.zero_()
    drafter.first_tokens.fill_(-1)
    verifier.pack(prefill.past_key_values)
    first_id = prefill.logits[:, -1].argmax(dim=-1, keepdim=True)
    del prefill
    committed = [first_id]
    logits = []
    position = 0
    produced = 0
    origin = 0
    stats = {
        "accepted_drafts": 0, "verifier_calls": 0, "packet_input_rows": 0, "stale_rows": 0,
        "draft_wave_ticks": 0, "rejected_packets": 0, "restarts": 0, "restart_kv_read_write_bytes": 0,
        "reused_packets": 0, "reused_stage_rows": 0, "reused_bytes": 0,
    }
    while position < 31:
        width = min(4, 31 - position)
        target = position - origin + width
        while produced < target:
            # Stop if a faulty captured wave stops advancing its draft cursor.
            assert stats["draft_wave_ticks"] < 1024, "Draft wave made no verified progress"
            drafter.graph.replay()
            stats["draft_wave_ticks"] += 1
            produced = int(drafter.signal.item())

        # Own these inputs, since the captured draft graph reuses its output buffer.
        candidate = drafter.ids[:, position:position + width + 1].clone()
        if position == 0 and force_id is not None:
            candidate[:, 1] = force_id
        assert torch.equal(candidate[:, :1], committed[-1][:, -1:])
        reused = first_pass_bundle(drafter, committed, candidate, position) if permit_reuse else None
        scores = verifier.packet(candidate[:, :-1], position, reused_first=reused)
        if reused is not None:
            stats["reused_packets"] += 1
            stats["reused_stage_rows"] += width
            hidden, kv = reused
            stats["reused_bytes"] += 2 * kv.numel() * kv.element_size() + hidden.numel() * hidden.element_size()
        predictions = scores.argmax(dim=-1)
        differences = predictions.ne(candidate[:, 1:]).nonzero()
        rejected = len(differences) != 0
        correct = int(differences[0, 1]) if rejected else width
        count = correct + int(rejected)
        stats["accepted_drafts"] += correct
        stats["verifier_calls"] += 1
        stats["packet_input_rows"] += width
        stats["stale_rows"] += width - count
        stats["rejected_packets"] += int(rejected)
        committed.append(predictions[:, :count])
        logits.append(scores[:, :count])
        position += count
        if rejected and position < 31:
            stats["restart_kv_read_write_bytes"] += restart_from_native(
                drafter, verifier, position, torch.cat(committed, dim=1),
            )
            stats["restarts"] += 1
            origin = position
            produced = 0
    return torch.cat(committed, dim=1), torch.cat(logits, dim=1), stats


def checked_request(model, drafter, verifier, prompt, permit_reuse, force_id=None):
    prefill_calls = 0

    def count_prefill(_module, _args, _result):
        nonlocal prefill_calls
        prefill_calls += 1

    hook = model.register_forward_hook(count_prefill)
    try:
        ids, logits, stats = verified_request(drafter, verifier, prompt, permit_reuse, force_id)
    finally:
        hook.remove()
    assert prefill_calls == 1, f"Expected exactly one native prefill, got {prefill_calls}"
    stats["prefill_calls"] = prefill_calls
    return ids, logits, stats


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2" and torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    model = load()
    paths = sorted((base / "traces").glob("validation*_0.pt"))
    training = sorted((base / "traces").glob("train*_0.pt"))
    assert len(paths) == len(training) == 4
    counts = torch.cat([trace(path)["slots"] for path in training]).ge(0).sum(dim=0).float()
    counts[0] = 0
    counts[3] = 0
    activity = (counts / counts.sum()).cuda()
    verifier = PacketVerifier(model, 8192)
    drafters = {
        "factor_free": FactorFreeDraft(model, 1, 8192),
        "compact_sequence": CompactDraft(model, 1, 8192, activity),
    }
    for drafter in drafters.values():
        drafter.track_first_pass = True
        drafter.first_hidden = torch.empty(32, 2048, device="cuda", dtype=model.dtype)
        drafter.first_tokens = torch.full((32,), -1, device="cuda", dtype=torch.long)
        drafter.first_extent = torch.zeros(1, device="cuda", dtype=torch.long)
        drafter.capture()
    variants = [(name, use_cache) for name in drafters for use_cache in (False, True)]
    report(phase="setup", step=1, of=1)
    report(phase="verify", step=0, of=len(paths))
    fields = (
        "accepted_drafts", "verifier_calls", "packet_input_rows", "stale_rows",
        "draft_wave_ticks", "rejected_packets", "restarts", "restart_kv_read_write_bytes",
        "token_mismatch", "logit_mismatch", "generated_kv_mismatch", "prefill_calls",
        "reused_packets", "reused_stage_rows", "reused_bytes",
    )
    totals = {
        name + ("_reuse" if use_cache else "_control"): {key: 0 for key in fields}
        for name, use_cache in variants
    }
    forced = {}
    for index, path in enumerate(paths):
        source = trace(path)
        prompt = source["prompt"].cuda()
        ref_ids, ref_kv, ref_logits = native(model, prompt, keep=True)
        assert torch.equal(ref_ids, source["gen"])
        ref_ids = ref_ids.cuda()
        ref_scores = torch.stack(ref_logits[1:], dim=1)
        ref_live = official_generated_kv(ref_kv, 8192, 31)
        del ref_kv, ref_logits
        request_stats = {}
        for layout, use_cache in variants:
            name = layout + ("_reuse" if use_cache else "_control")
            drafter = drafters[layout]
            ids, logits, stats = checked_request(model, drafter, verifier, prompt, use_cache)
            stats.update(compare(logits, ref_scores, verifier.generated_kv(31), ref_live))
            assert int(ids.ne(ref_ids).sum()) == stats["token_mismatch"]
            record("verified", trace=path.name, method=name, forced_rejection=False, **stats)
            request_stats[name] = stats
            for key in totals[name]:
                totals[name][key] += stats[key]
            if index == 0:
                wrong_id = (int(ref_ids[0, 1]) + 1) % 49152
                ids, logits, result = checked_request(model, drafter, verifier, prompt, use_cache, force_id=wrong_id)
                assert result["restarts"] >= 1 and result["stale_rows"] >= 3
                result.update(compare(logits, ref_scores, verifier.generated_kv(31), ref_live))
                assert int(ids.ne(ref_ids).sum()) == result["token_mismatch"]
                record("verified", trace=path.name, method=name, forced_rejection=True, **result)
                forced[name] = result
        report(phase="verify", step=index + 1, of=len(paths), m={
            "factor_free_reused_packets": request_stats["factor_free_reuse"]["reused_packets"],
            "compact_reused_packets": request_stats["compact_sequence_reuse"]["reused_packets"],
            "compact_token_mismatch": request_stats["compact_sequence_reuse"]["token_mismatch"],
        })

    summary = {"evaluated_ids_per_path": 32 * len(paths), "totals": totals, "forced_rejection": forced}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("SUMMARY", json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
