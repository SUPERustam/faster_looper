"""Audit exact recurrent packet verification with native per-token attention."""
import json
import os

import torch
from torch.nn import functional as F

from common import base, fwd, load, native, out, record, report
from fast import Fast
from wave import flash_attn_with_kvcache


class PacketVerifier(Fast):
    def __init__(self, model, length):
        super().__init__(model, 1, length)
        self.borrowed_first = None
        self.first_copy_rows = 0
        self.materialized_on_fallback = 0
        self.fallback_committed_rows = 0
        self.lengths = [
            torch.tensor([length + offset + 1], dtype=torch.int32, device="cuda")
            for offset in range(31)
        ]

    def prepare(self, cache, draft_first=None):
        self.borrowed_first = draft_first
        self.first_copy_rows = 0
        self.materialized_on_fallback = 0
        self.fallback_committed_rows = 0
        if draft_first is None:
            self.pack(cache)
            self.first_copy_rows = self.n
            return
        assert draft_first.shape == self.kv[:, :, 0].shape
        for axis, states in enumerate((cache.key_cache, cache.value_cache)):
            for plane, state in enumerate(states[24:], start=24):
                self.kv[axis, plane % 24, plane // 24, :, :self.n].copy_(state.transpose(1, 2))

    def first_kv(self):
        return self.borrowed_first if self.borrowed_first is not None else self.kv[:, :, 0]

    def materialize_first(self, committed):
        end = self.n + committed
        self.kv[:, :, 0, :, :end].copy_(self.borrowed_first[:, :, :, :end])
        self.borrowed_first = None
        self.first_copy_rows += end
        self.materialized_on_fallback += 1
        self.fallback_committed_rows += committed

    def packet(self, tokens, start, reused_first=None):
        width = tokens.shape[-1]
        assert tokens.shape == (1, width) and 0 <= start < start + width <= 31
        stop = start + width
        pos = slice(self.n + start, self.n + stop)
        cos = self.cos[start:stop, None, :].unsqueeze(0)
        sin = self.sin[start:stop, None, :].unsqueeze(0)
        first_recurrent_pass = 0
        if reused_first is None:
            if self.borrowed_first is not None:
                self.materialize_first(start)
            hidden = self.m.model.embed_tokens(tokens)
        else:
            hidden, kv = reused_first
            if self.borrowed_first is None:
                self.kv[:, :, 0, :, pos].copy_(kv)
                self.first_copy_rows += width
            first_recurrent_pass = 1

        def rotate(x):
            half = torch.cat((-x[..., 64:], x[..., :64]), dim=-1)
            return x * cos + half * sin

        for recurrent_pass in range(first_recurrent_pass, 4):
            for layer_id, layer in enumerate(self.m.model.layers):
                qkv_weight, gate_up_weight = self.ws[layer_id]
                qkv = self.linear(self.norm(layer.input_layernorm, hidden), qkv_weight)
                q, k, v = qkv.reshape(1, width, 3, 16, 128).unbind(2)
                q = rotate(q)
                key, value = self.kv[:, layer_id, recurrent_pass].unbind(0)
                key[:, pos].copy_(rotate(k))
                value[:, pos].copy_(v)
                outputs = [
                    flash_attn_with_kvcache(
                        q[:, row:row + 1].contiguous(), key, value,
                        cache_seqlens=self.lengths[start + row], num_splits=self.sp,
                    )
                    for row in range(width)
                ]
                attention = torch.cat(outputs, dim=1).reshape(1, width, 2048)
                projected = self.linear(attention, layer.self_attn.o_proj.weight)
                hidden = hidden + self.norm(layer.input_layernorm_2, projected)
                gate, up = self.linear(self.norm(layer.post_attention_layernorm, hidden), gate_up_weight).chunk(2, dim=-1)
                down = self.linear(F.silu(gate) * up, layer.mlp.down_proj.weight)
                hidden = hidden + self.norm(layer.post_attention_layernorm_2, down)
            hidden = self.norm(self.m.model.norm, hidden)
        return self.linear(hidden, self.m.lm_head.weight)

    def decode(self, tokens, width):
        return torch.cat(
            [self.packet(tokens[:, start:start + width], start) for start in range(0, 31, width)],
            dim=1,
        )

    def generated_kv(self, count):
        # The full native-layout view is only assembled for the post-request parity audit.
        tail = slice(self.n, self.n + count)
        if self.borrowed_first is None:
            return self.kv[:, :, :, :, tail]
        return torch.cat((self.borrowed_first[:, :, :, tail].unsqueeze(2), self.kv[:, :, 1:, :, tail]), dim=2)


def official_generated_kv(cache, n, count):
    axes = []
    pos = slice(n, n + count)
    for states in (cache.key_cache, cache.value_cache):
        ordered = [state[:, :, pos].transpose(1, 2) for state in states]
        axes.append(torch.stack(ordered).unflatten(0, (4, 24)).transpose(0, 1))
    return torch.stack(axes)


def compare(logits, reference, kv, ref_kv):
    assert logits.shape == reference.shape and kv.shape == ref_kv.shape
    assert logits.dtype == reference.dtype == kv.dtype == ref_kv.dtype == torch.bfloat16
    argmax = logits.argmax(dim=-1).ne(reference.argmax(dim=-1))
    delta = logits.float() - reference.float()
    return {
        "token_mismatch": int(argmax.sum()),
        "logit_mismatch": int(logits.view(torch.int16).ne(reference.view(torch.int16)).sum()),
        "max_abs_logit": float(delta.abs().max()),
        "generated_kv_mismatch": int(kv.view(torch.int16).ne(ref_kv.view(torch.int16)).sum()),
    }


def stock_decode(model, prefill, tokens, width):
    cache = prefill
    logits = []
    for packet in tokens.split(width, dim=1):
        output = fwd(model, packet, cache, k=packet.shape[1])
        logits.append(output.logits)
        cache = output.past_key_values
    return torch.cat(logits, dim=1), cache


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2" and torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    model = load()
    paths = sorted((base / "traces").glob("validation*_0.pt"))
    assert len(paths) == 4
    verifier = PacketVerifier(model, 8192)
    methods = ("grouped1", "grouped2", "grouped4", "stock4")
    totals = {method: {k: 0 for k in ("token_mismatch", "logit_mismatch", "generated_kv_mismatch")} for method in methods}
    rollback = []
    report(phase="setup", step=1, of=1)
    report(phase="parity", step=0, of=len(paths))
    for index, path in enumerate(paths, 1):
        trace = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
        prompt = trace["prompt"].cuda()
        ref_ids, ref_cache, ref_log = native(model, prompt, keep=True)
        assert torch.equal(ref_ids, trace["gen"])
        reference = torch.stack(ref_log[1:], dim=1)
        ref_kv = official_generated_kv(ref_cache, verifier.n, 31)
        del ref_cache, ref_log
        tokens = ref_ids[:, :31].cuda()
        prefill = fwd(model, prompt).past_key_values
        report_row = {}
        for width in (1, 2, 4):
            verifier.pack(prefill)
            logits = verifier.decode(tokens, width)
            result = compare(logits, reference, verifier.generated_kv(31), ref_kv)
            method = f"grouped{width}"
            for name in totals[method]:
                totals[method][name] += result[name]
            report_row[method] = result["token_mismatch"]
            record("parity", trace=path.name, method=method, **result)
            if width == 1:
                assert not any(result.values()), f"Width-one parity failed for {path.name}: {result}"
        verifier.pack(prefill)
        wrong = tokens[:, :4].clone()
        wrong[:, 1].add_(1).remainder_(49152)
        verdict = verifier.packet(wrong, 0)
        rejection = verdict[:, :1].argmax(dim=-1).ne(wrong[:, 1:2])
        assert bool(rejection.item()), "Injected draft should be rejected at the first verifier prediction"
        verdict = verifier.packet(tokens[:, 1:5], 1)
        result = compare(verdict, reference[:, 1:5], verifier.generated_kv(5), ref_kv[:, :, :, :, :5])
        rollback.append(result)
        record("rollback", trace=path.name, committed_inputs=1, checked_retry_rows=4, **result)

        logits, cache = stock_decode(model, prefill, tokens, width=4)
        result = compare(logits, reference, official_generated_kv(cache, verifier.n, 31), ref_kv)
        del prefill, cache
        for name in totals["stock4"]:
            totals["stock4"][name] += result[name]
        report_row["stock4"] = result["token_mismatch"]
        record("parity", trace=path.name, method="stock4", **result)
        report(phase="parity", step=index, of=len(paths), m=report_row)

    summary = {"evaluated_token_decisions": 31 * len(paths), "parity": totals, "rollback": rollback}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("SUMMARY", json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
