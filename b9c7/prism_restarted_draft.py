"""Compare shortlisted and exhaustive unsigned sparse reranking for live-pair drafts."""
import json
import math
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


def gather_rows(panel, positions):
    return panel.gather(2, positions.unsqueeze(-1).expand(*positions.shape, panel.shape[-1]))


def magnitude_scores(key, value, shared_key, shared_value, q, wk, wv, fixed, optional):
    q_scaled = (q.float() * wk[..., None]).bfloat16().float()
    all_logits = (shared_key @ q_scaled.unsqueeze(-1)).squeeze(-1) / math.sqrt(128)
    selected = torch.cat((fixed, optional), dim=-1)
    actual_key = gather_rows(key, selected).float()
    actual_logits = (actual_key @ q.float().unsqueeze(-1)).squeeze(-1) / math.sqrt(128)
    fixed_count = fixed.shape[-1]
    raw_fixed, raw_optional = actual_logits.split((fixed_count, optional.shape[-1]), dim=-1)
    all_logits.scatter_(2, fixed, raw_fixed)
    shift = torch.maximum(all_logits.amax(dim=-1, keepdim=True), raw_optional.amax(dim=-1, keepdim=True))
    a = (all_logits - shift).exp()
    b = (raw_optional - shift).exp()
    values = shared_value * wv[..., None, None]
    fixed_values = gather_rows(value, fixed).float()
    fixed_weights = a.gather(2, fixed)
    numerator = (a.unsqueeze(-2) @ values) + (
        fixed_weights.unsqueeze(-2) @ (fixed_values - gather_rows(values, fixed))
    )
    center = numerator / a.sum(dim=-1, keepdim=True).unsqueeze(-1)
    before = torch.nn.functional.pad(a.cumsum(-1)[..., :-1], (1, 0))
    after = torch.nn.functional.pad(a.flip(-1).cumsum(-1).flip(-1)[..., 1:], (0, 1))
    other_mass = (before + after).gather(2, optional)
    delta = (
        b.unsqueeze(-1) * (gather_rows(value, optional).float() - center)
        - a.gather(2, optional).unsqueeze(-1) * (gather_rows(values, optional) - center)
    ) / (other_mass + b).unsqueeze(-1)
    return delta.square().sum(dim=-1)


class RerankedDraft(LivePairDraft):
    def __init__(self, model, batch, length, activity, shortlist):
        super().__init__(model, batch, length, activity)
        self.shortlist = shortlist

    def rerank(self, layer, keys, values, order):
        wk, wv = self.w[layer].unbind(0)
        fixed = order[..., :64]
        stop = 64 + self.shortlist
        optional = order[..., 64:stop]

        def shared_panel(rows, weights):
            first = rows[1].float() * weights[:, 1, None, None]
            first.addcmul_(rows[2].float(), weights[:, 2, None, None])
            return first.bfloat16().float()

        shared_key, shared_value = shared_panel(keys, wk), shared_panel(values, wv)
        scores = torch.zeros_like(optional, dtype=torch.float32)
        for stage in (1, 2):
            scores.add_(self.activity[stage] * magnitude_scores(
                keys[stage], values[stage], shared_key, shared_value, self.prefill_query[layer, stage],
                wk[:, stage], wv[:, stage], fixed, optional,
            ))
        permutation = scores.argsort(dim=-1, descending=True, stable=True)
        return torch.cat((fixed, optional.gather(2, permutation), order[..., stop:]), dim=-1)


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
    return torch.cat(committed, dim=1), torch.cat(logits, dim=1), stats


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2" and torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    model = load()
    paths = sorted((base / "traces").glob("validation*_0.pt"))
    training = sorted((base / "traces").glob("train*_0.pt"))
    assert len(paths) == len(training) == 4
    counts = torch.cat([trace(path)["slots"] for path in training]).ge(0).sum(dim=0).float()
    counts[0] = 0
    verifier = PacketVerifier(model, 8192)
    live_counts = counts.clone()
    live_counts[3] = 0
    live_activity = (live_counts / live_counts.sum()).cuda()
    drafters = {
        "factor_free": FactorFreeDraft(model, 1, 8192),
        "live_pair_fit": LivePairDraft(model, 1, 8192, live_activity),
        "shortlist_unsigned": RerankedDraft(model, 1, 8192, live_activity, shortlist=2048),
        "full_unsigned": RerankedDraft(model, 1, 8192, live_activity, shortlist=8192 - 64),
    }
    packed_variants = tuple(arm for name, arm in drafters.items() if name != "factor_free")
    assert all(arm.used == 1088 and arm.kv.shape == packed_variants[0].kv.shape for arm in packed_variants)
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
    paired = []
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
        request_stats = {}
        for name, drafter in drafters.items():
            ids, logits, stats = verify_restarted(
                drafter, verifier, prompt, first, prefill.past_key_values,
            )
            stats.update(compare(logits, ref_scores, verifier.generated_kv(31), ref_live))
            assert int(ids.ne(ref_ids).sum()) == stats["token_mismatch"]
            record("verified", trace=path.name, method=name, forced_rejection=False, **stats)
            request_stats[name] = stats
            for key in totals[name]:
                totals[name][key] += stats[key]
            if index == 0:
                wrong_id = (int(ref_ids[0, 1]) + 1) % 49152
                ids, logits, result = verify_restarted(
                    drafter, verifier, prompt, first, prefill.past_key_values, force_id=wrong_id,
                )
                assert result["restarts"] >= 1 and result["stale_rows"] >= 3
                result.update(compare(logits, ref_scores, verifier.generated_kv(31), ref_live))
                assert int(ids.ne(ref_ids).sum()) == result["token_mismatch"]
                record("verified", trace=path.name, method=name, forced_rejection=True, **result)
                forced[name] = result
        baseline = request_stats["factor_free"]
        for name, stats in request_stats.items():
            if name == "factor_free":
                continue
            paired.append({
                "trace": path.name, "method": name,
                "accepted_delta": stats["accepted_drafts"] - baseline["accepted_drafts"],
                "verifier_call_delta": stats["verifier_calls"] - baseline["verifier_calls"],
                "wave_tick_delta": stats["draft_wave_ticks"] - baseline["draft_wave_ticks"],
            })
        report(phase="verify", step=index + 1, of=len(paths), m={
            f"{name}_accepted": values["accepted_drafts"] for name, values in request_stats.items()
        })
        del prefill

    summary = {"evaluated_ids_per_path": 32 * len(paths), "totals": totals,
               "paired_prompts": paired, "forced_rejection": forced}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("SUMMARY", json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
