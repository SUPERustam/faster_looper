"""Audit compact common-panel layouts for the two live recurrent draft consumers."""
import json
import os

import torch

from common import base, fwd, load, native, out, record, report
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


class AuditPackedDraft(LivePairDraft):
    audit_ticks = True

    def __init__(self, model, batch, length, activity):
        assert batch == 1
        super().__init__(model, batch, length, activity)
        self.audit_state = torch.empty(4, 3, device="cuda", dtype=torch.long)
        self.audit_logits = torch.empty(4, model.config.vocab_size, device="cuda", dtype=model.dtype)


class GuardedPackedDraft(AuditPackedDraft):
    guard_idle_shared = True


class SequencePairDraft(GuardedPackedDraft):
    common_query_layout = "sequence"


class GroupedPairDraft(GuardedPackedDraft):
    common_query_layout = "grouped"


def compare_ticks(control, candidate, shared_length):
    control_state, control_words = control
    guarded_state, guarded_words = candidate
    t = min(len(control_state), len(guarded_state))
    before = control_state[:t]
    after = guarded_state[:t]
    matching_ticks = before.eq(after).all(dim=(1, 2))
    live = matching_ticks[:, None] & before[..., 2].bool()
    word_mismatch = control_words[:t].ne(guarded_words[:t]) & live.unsqueeze(-1)
    late_live = guarded_state[:, 1:3, 2].sum(dim=1)
    zero, one, two = [int(late_live.eq(count).sum()) for count in range(3)]
    result = {
        "control_ticks": len(control_state), "guarded_ticks": len(guarded_state),
        "different_state_ticks": int((~matching_ticks).sum()) + abs(len(control_state) - len(guarded_state)),
        "live_logit_words_checked": int(live.sum()) * control_words.shape[-1],
        "live_logit_word_mismatch": int(word_mismatch.sum()),
        "empty_ticks": zero, "one_consumer_ticks": one, "two_consumer_ticks": two,
        "control_query_rows": 4 * len(control_state),
        "compact_query_rows": 2 * len(guarded_state),
        "logical_shared_cache_rows": (one + two) * shared_length + zero,
    }
    result["query_rows_avoided"] = result["control_query_rows"] - result["compact_query_rows"]
    return result


def restart_from_native(drafter, verifier, position, token):
    """Replace the generated KV history of all live draft passes."""
    depth = drafter.commit_stage + 1
    source = verifier.generated_kv(position)
    if drafter.late:
        drafter.first[:, :, :, drafter.n:drafter.n + position].copy_(source[:, :, 0])
        drafter.kv[:, :, 1:depth, :, drafter.used:drafter.used + position].copy_(source[:, :, 1:depth])
    else:
        drafter.kv[:, :, :depth, :, drafter.n:drafter.n + position].copy_(source[:, :, :depth])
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


def verify_restarted(drafter, verifier, prompt, native_prefill_id, prefill_cache, force_id=None):
    verifier.pack(prefill_cache)
    drafter.reset(prompt, False)
    assert torch.equal(drafter.ids[:, :1], native_prefill_id)
    committed = [native_prefill_id]
    logits = []
    tick_state, tick_words = [], []
    position = 0
    produced = 0
    origin = 0
    stats = {
        "accepted_drafts": 0, "verifier_calls": 0, "packet_input_rows": 0, "stale_rows": 0,
        "draft_wave_ticks": 0, "rejected_packets": 0, "restarts": 0, "restart_kv_read_write_bytes": 0,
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
            if drafter.audit_ticks:
                tick_state.append(drafter.audit_state.clone())
                tick_words.append(drafter.audit_logits.view(torch.int16).clone())

        # Own these inputs, since the captured draft graph reuses its output buffer.
        candidate = drafter.ids[:, position:position + width + 1].clone()
        if position == 0 and force_id is not None:
            candidate[:, 1] = force_id
        scores = verifier.packet(candidate[:, :-1], position)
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
                drafter, verifier, position, predictions[:, count - 1:count],
            )
            stats["restarts"] += 1
            origin = position
            produced = 0
    audit = None
    if drafter.audit_ticks:
        audit = (torch.stack(tick_state).cpu(), torch.stack(tick_words).cpu())
    return torch.cat(committed, dim=1), torch.cat(logits, dim=1), stats, audit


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
        "guarded_four": GuardedPackedDraft(model, 1, 8192, activity),
        "compact_sequence": SequencePairDraft(model, 1, 8192, activity),
        "compact_grouped": GroupedPairDraft(model, 1, 8192, activity),
    }
    shared_length = drafters["guarded_four"].c.shape[3]
    assert all(arm.c.shape[3] == shared_length == 7104 for name, arm in drafters.items() if name != "factor_free")
    for drafter in drafters.values():
        drafter.capture()
    report(phase="setup", step=1, of=1)
    report(phase="verify", step=0, of=len(paths))
    fields = (
        "accepted_drafts", "verifier_calls", "packet_input_rows", "stale_rows",
        "draft_wave_ticks", "rejected_packets", "restarts", "restart_kv_read_write_bytes",
        "token_mismatch", "logit_mismatch", "generated_kv_mismatch",
    )
    totals = {name: {key: 0 for key in fields} for name in drafters}
    forced = {}
    paired = {name: [] for name in ("compact_sequence", "compact_grouped")}
    forced_pair = {}
    for index, path in enumerate(paths):
        source = trace(path)
        prompt = source["prompt"].cuda()
        ref_ids, ref_kv, ref_logits = native(model, prompt, keep=True)
        assert torch.equal(ref_ids, source["gen"])
        ref_ids = ref_ids.cuda()
        ref_scores = torch.stack(ref_logits[1:], dim=1)
        ref_live = official_generated_kv(ref_kv, 8192, 31)
        del ref_kv, ref_logits
        prefill = fwd(model, prompt)
        first = prefill.logits[:, -1].argmax(dim=-1, keepdim=True)
        request_stats, audits, forced_audits = {}, {}, {}
        for name, drafter in drafters.items():
            ids, logits, stats, audit = verify_restarted(
                drafter, verifier, prompt, first, prefill.past_key_values,
            )
            stats.update(compare(logits, ref_scores, verifier.generated_kv(31), ref_live))
            assert int(ids.ne(ref_ids).sum()) == stats["token_mismatch"]
            record("verified", trace=path.name, method=name, forced_rejection=False, **stats)
            request_stats[name] = stats
            audits[name] = audit
            for key in totals[name]:
                totals[name][key] += stats[key]
            if index == 0:
                wrong_id = (int(ref_ids[0, 1]) + 1) % 49152
                ids, logits, result, audit = verify_restarted(
                    drafter, verifier, prompt, first, prefill.past_key_values, force_id=wrong_id,
                )
                assert result["restarts"] >= 1 and result["stale_rows"] >= 3
                result.update(compare(logits, ref_scores, verifier.generated_kv(31), ref_live))
                assert int(ids.ne(ref_ids).sum()) == result["token_mismatch"]
                record("verified", trace=path.name, method=name, forced_rejection=True, **result)
                forced[name] = result
                forced_audits[name] = audit
        measures = {}
        for layout, comparisons in paired.items():
            comparison = compare_ticks(audits["guarded_four"], audits[layout], shared_length)
            record("tick_parity", trace=path.name, method=layout, forced_rejection=False, **comparison)
            comparisons.append(comparison)
            if index == 0:
                forced_pair[layout] = compare_ticks(forced_audits["guarded_four"], forced_audits[layout], shared_length)
                record("tick_parity", trace=path.name, method=layout, forced_rejection=True, **forced_pair[layout])
            for metric in ("query_rows_avoided", "different_state_ticks", "live_logit_word_mismatch"):
                measures[layout + "_" + metric] = comparison[metric]
        report(phase="verify", step=index + 1, of=len(paths), m=measures)
        del prefill

    tick_totals = {
        layout: {name: sum(row[name] for row in comparisons) for name in comparisons[0]}
        for layout, comparisons in paired.items()
    }
    summary = {
        "evaluated_ids_per_path": 32 * len(paths), "totals": totals,
        "tick_totals": tick_totals, "paired_prompts": paired,
        "forced_rejection": forced, "forced_tick_parity": forced_pair,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("SUMMARY", json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
