"""Verify live-only prefill packing against the same compact draft graph."""
import json
import os

import torch

from common import base, load, native, out, record, report
from prism_greedy import trace
from prism_restarted_draft import CompactDraft, FactorFreeDraft, checked_request
from prism_verifier import PacketVerifier, compare, official_generated_kv


def snapshot(drafter):
    return (
        torch.stack(drafter.pack_indices),
        drafter.c.clone(),
        drafter.kv[:, :, 1:3, :, :drafter.used].clone(),
    )


def pack_mismatches(drafter, reference):
    indices, common, private = reference
    bad_indices = torch.stack(drafter.pack_indices).ne(indices).sum()
    bad = torch.zeros(2, device=common.device, dtype=torch.int64)
    for layer in range(24):
        bad[0].add_(drafter.c[:, layer].view(torch.int16).ne(common[:, layer].view(torch.int16)).sum())
        packed = drafter.kv[:, layer, 1:3, :, :drafter.used]
        bad[1].add_(packed.view(torch.int16).ne(private[:, layer].view(torch.int16)).sum())
    return [int(bad_indices), *bad.tolist()]


def audited_path(model, drafter, verifier, prompt, reference, force_at):
    ref_ids, ref_scores, ref_live = reference
    wrong_id = None if force_at is None else (int(ref_ids[0, force_at + 1]) + 1) % 49152
    ids, scores, stats = checked_request(
        model, drafter, verifier, prompt, lazy_first=True, force_id=wrong_id,
        force_at=0 if force_at is None else force_at,
    )
    stats.update(compare(scores, ref_scores, verifier.generated_kv(31), ref_live))
    assert int(ids.ne(ref_ids).sum()) == stats["token_mismatch"]
    return stats


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2" and torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    model = load()
    validation = sorted((base / "traces").glob("validation*_0.pt"))
    training = sorted((base / "traces").glob("train*_0.pt"))
    assert len(validation) == len(training) == 4
    counts = torch.cat([trace(path)["slots"] for path in training]).ge(0).sum(dim=0).float()
    counts[0] = 0
    counts[3] = 0
    activity = (counts / counts.sum()).cuda()
    length = 8192
    verifier = PacketVerifier(model, length)
    compact = CompactDraft(model, 1, length, activity)
    dense = FactorFreeDraft(model, 1, length)
    for drafter in (dense, compact):
        drafter.track_first_pass = True
        drafter.first_hidden = torch.empty(32, 2048, device="cuda", dtype=model.dtype)
        drafter.first_tokens = torch.full((32,), -1, device="cuda", dtype=torch.long)
        drafter.first_extent = torch.zeros(1, device="cuda", dtype=torch.long)
        drafter.capture()
    compact.capture_pack_indices = True
    assert compact.w[..., (0, 3)].count_nonzero().item() == 0
    skipped_plane_bytes = compact.first[:, :, :, :1].numel() * compact.first.element_size()
    avoided_pack_bytes = 2 * skipped_plane_bytes * (length + length - compact.used + 2 * compact.used)
    report(phase="setup", step=1, of=1)
    report(phase="verify", step=0, of=len(validation))
    rows = []
    for step, path in enumerate(validation, 1):
        source = trace(path)
        prompt = source["prompt"].cuda()
        ref_ids, ref_kv, ref_logits = native(model, prompt, keep=True)
        assert torch.equal(ref_ids, source["gen"])
        reference = (ref_ids.cuda(), torch.stack(ref_logits[1:], dim=1), official_generated_kv(ref_kv, length, 31))
        del ref_kv, ref_logits
        cases = (None, 0, 4) if step == 1 else (None,)
        for force_at in cases:
            dense_stats = audited_path(model, dense, verifier, prompt, reference, force_at)
            compact.pack_live_only = False
            full_stats = audited_path(model, compact, verifier, prompt, reference, force_at)
            full_pack = snapshot(compact)
            compact.pack_live_only = True
            live_stats = audited_path(model, compact, verifier, prompt, reference, force_at)
            indices, common, private = pack_mismatches(compact, full_pack)
            del full_pack
            stats = {
                "trace": path.name, "force_at": force_at,
                "selector_index_mismatch": indices, "common_word_mismatch": common,
                "private_word_mismatch": private, "avoidable_pack_bytes": avoided_pack_bytes,
                "different_request_counters": [key for key, value in full_stats.items() if live_stats[key] != value],
                "factor_free": dense_stats, "full_pack": full_stats, "live_pack": live_stats,
            }
            record("requests", **stats)
            rows.append(stats)
        report(phase="verify", step=step, of=len(validation), m={
            "avoidable_pack_bytes": avoided_pack_bytes,
            "max_pack_mismatch": max(max(row[key] for key in (
                "selector_index_mismatch", "common_word_mismatch", "private_word_mismatch",
            )) for row in rows),
        })
    summary = {
        "retained_rows_per_head": compact.used,
        "avoidable_pack_bytes_per_request": avoided_pack_bytes,
        "cases": len(rows),
        "max_pack_mismatch": max(max(row[key] for key in (
            "selector_index_mismatch", "common_word_mismatch", "private_word_mismatch",
        )) for row in rows),
        "num_changed_compact_schedules": sum(bool(row["different_request_counters"]) for row in rows),
        "num_native_parity_failures": sum(any(row[arm][key] for key in (
            "token_mismatch", "logit_mismatch", "generated_kv_mismatch",
        )) for row in rows for arm in ("factor_free", "full_pack", "live_pack")),
        "lazy_forced_fallbacks": [row["live_pack"]["fallback_committed_rows"] for row in rows if row["force_at"] is not None],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
