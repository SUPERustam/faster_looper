"""Audit paired recurrent packing with one KV read in the selector."""
import json
import os
import re
import subprocess
from pathlib import Path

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


def score_binaries():
    binaries = []
    cache = Path(os.environ["TRITON_CACHE_DIR"])
    dump = "/usr/local/cuda/bin/cuobjdump"
    for binary in sorted(cache.glob("*/_score.cubin")):
        sass = subprocess.check_output([dump, "--dump-sass", str(binary)], text=True)
        resources = subprocess.check_output([dump, "--dump-resource-usage", str(binary)], text=True)
        binaries.append({
            "cache_key": binary.parent.name,
            "kv_vector_loads": len(re.findall(r"\bLDG(?:\.\w+)*\.128\b", sass)),
            "local_instructions": len(re.findall(r"\b(?:LDL|STL)\b", sass)),
            "resources": resources.strip(),
        })
    return sorted(binaries, key=lambda row: row["kv_vector_loads"])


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
    compact.pack_live_only = True
    assert compact.w[..., (0, 3)].count_nonzero().item() == 0
    bytes_per_plane_row = compact.first[:, :, :, :1].numel() * compact.first.element_size()
    avoided_pack_bytes = 2 * bytes_per_plane_row * length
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
            compact.reuse_score_loads = False
            reload_stats = audited_path(model, compact, verifier, prompt, reference, force_at)
            reload_pack = snapshot(compact)
            compact.reuse_score_loads = True
            single_read_stats = audited_path(model, compact, verifier, prompt, reference, force_at)
            indices, common, private = pack_mismatches(compact, reload_pack)
            del reload_pack
            stats = {
                "trace": path.name, "force_at": force_at,
                "selector_index_mismatch": indices, "common_word_mismatch": common,
                "private_word_mismatch": private, "avoidable_pack_bytes": avoided_pack_bytes,
                "different_request_counters": [key for key, value in reload_stats.items() if single_read_stats[key] != value],
                "factor_free": dense_stats, "reload_score": reload_stats, "single_read_score": single_read_stats,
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
        )) for row in rows for arm in ("factor_free", "reload_score", "single_read_score")),
        "lazy_forced_fallbacks": [row["single_read_score"]["fallback_committed_rows"] for row in rows if row["force_at"] is not None],
    }
    report(phase="compile_audit", step=0, of=1)
    binaries = score_binaries()
    summary["score_binaries"] = binaries
    metrics = {"score_binaries_found": len(binaries)}
    if len(binaries) == 2:
        metrics.update(min_score_vector_loads=binaries[0]["kv_vector_loads"],
                       max_score_vector_loads=binaries[1]["kv_vector_loads"])
    report(phase="compile_audit", step=1, of=1, m=metrics)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
