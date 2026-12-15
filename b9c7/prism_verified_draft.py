"""One three-pass draft stream, exact packet verification, then exact continuation."""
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


def verify_stream(verifier, stream, native_prefill_id, prefill_cache, force_rejection=False):
    """Commit through the first different guess, then run one exact query per token."""
    verifier.pack(prefill_cache)
    assert stream.shape == (1, 32) and torch.equal(stream[:, :1], native_prefill_id)
    if force_rejection:
        stream = stream.clone()
        stream[:, 1].add_(1).remainder_(49152)

    committed = [native_prefill_id]
    logits = []
    position = 0
    use_drafts = True
    stats = {"accepted_drafts": 0, "packet_calls": 0, "packet_input_rows": 0,
             "fallback_calls": 0, "stale_rows": 0}
    while position < 31:
        if use_drafts:
            width = min(4, 31 - position)
            packet = stream[:, position:position + width]
            proposed = stream[:, position + 1:position + width + 1]
            scores = verifier.packet(packet, position)
            predictions = scores.argmax(dim=-1)
            differences = predictions.ne(proposed).nonzero()
            correct = int(differences[0, 1]) if len(differences) else width
            count = min(correct + 1, width)
            stats["accepted_drafts"] += correct
            stats["packet_calls"] += 1
            stats["packet_input_rows"] += width
            stats["stale_rows"] += width - count
            use_drafts = not len(differences)
        else:
            scores = verifier.packet(committed[-1][:, -1:], position)
            predictions = scores.argmax(dim=-1)
            count = 1
            stats["fallback_calls"] += 1
        # The input for the prediction at the first mismatch still has an exact prefix.
        committed.append(predictions[:, :count])
        logits.append(scores[:, :count])
        position += count
    stats["verifier_calls"] = stats["packet_calls"] + stats["fallback_calls"]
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
    activity = (counts / counts.sum()).cuda()
    verifier = PacketVerifier(model, 8192)
    drafters = {"factor_free_draft": FactorFreeDraft(model, 1, 8192),
                "packed_draft": PackedDraft(model, 1, 8192, activity)}
    for drafter in drafters.values():
        drafter.capture()
    report(phase="setup", step=1, of=1)
    report(phase="verify", step=0, of=len(paths))
    fields = ("accepted_drafts", "packet_calls", "packet_input_rows", "fallback_calls",
              "stale_rows", "verifier_calls", "draft_wave_ticks", "token_mismatch",
              "logit_mismatch", "generated_kv_mismatch")
    totals = {name: {key: 0 for key in fields} for name in drafters}
    forced = {}
    request_win = []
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
            stream, _, _ = drafter(prompt)
            stream = stream.cuda()
            ids, logits, stats = verify_stream(verifier, stream, first, prefill.past_key_values)
            stats.update(compare(logits, ref_scores, verifier.generated_kv(31), ref_live))
            assert int(ids.ne(ref_ids).sum()) == stats["token_mismatch"]
            stats["draft_wave_ticks"] = drafter.ticks
            stats["draft_raw_id_mismatch"] = int(stream.ne(ref_ids).sum())
            record("verified", trace=path.name, method=name, forced_rejection=False, **stats)
            request_stats[name] = stats
            for key in totals[name]:
                totals[name][key] += stats[key]
            if index == 0:
                wrong_id = (int(ref_ids[0, 1]) + 1) % 49152
                forced_stream = stream.clone()
                forced_stream[:, 1] = (wrong_id - 1) % 49152
                ids, logits, result = verify_stream(
                    verifier, forced_stream, first, prefill.past_key_values, force_rejection=True,
                )
                assert result["accepted_drafts"] == 0 and result["stale_rows"] == 3
                result.update(compare(logits, ref_scores, verifier.generated_kv(31), ref_live))
                assert int(ids.ne(ref_ids).sum()) == result["token_mismatch"]
                record("verified", trace=path.name, method=name, forced_rejection=True, **result)
                forced[name] = result
        request_win.append({
            "trace": path.name,
            "accepted_delta": request_stats["packed_draft"]["accepted_drafts"] - request_stats["factor_free_draft"]["accepted_drafts"],
            "verifier_call_delta": request_stats["packed_draft"]["verifier_calls"] - request_stats["factor_free_draft"]["verifier_calls"],
        })
        report(phase="verify", step=index + 1, of=len(paths), m={
            f"{name}_accepted": values["accepted_drafts"] for name, values in request_stats.items()
        })
        del prefill

    summary = {"evaluated_ids_per_path": 32 * len(paths), "totals": totals,
               "paired_prompts": request_win, "forced_rejection": forced}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("SUMMARY", json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
