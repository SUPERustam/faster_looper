"""Greedy parity for B9C7 native-prefill sparse corrections, without latency measurement."""
import json
import os

import torch

from codec import Fast, Panel
from common import base, load, native, out, record, report


def trace(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


class NativePrefillPanel(Panel):
    def __init__(self, model, batch, length, activity):
        super().__init__(model, batch, length, kind="late")
        self.activity = activity

    def reset(self, tokens, force):
        self.last_q = [[] for _ in self.m.model.layers]
        self.last_rope = []

        def capture_query(buffer):
            def hook(_module, _args, output):
                buffer.append(output[:, -1].unflatten(-1, (16, 128)).clone())
            return hook

        def capture_rope(_module, _args, output):
            self.last_rope.append(tuple(x[:, -1].clone() for x in output))

        hooks = [
            layer.self_attn.q_proj.register_forward_hook(capture_query(buffer))
            for layer, buffer in zip(self.m.model.layers, self.last_q)
        ]
        hooks.append(self.m.model.rotary_emb.register_forward_hook(capture_rope))
        try:
            super().reset(tokens, force)
        finally:
            for hook in hooks:
                hook.remove()
            del self.last_q, self.last_rope

    def pack(self, cache):
        assert len(self.last_rope) == 1 and all(len(buffer) == 4 for buffer in self.last_q)
        raw_query = torch.stack([torch.stack(buffer) for buffer in self.last_q])
        cos, sin = (x[:, None, :] for x in self.last_rope[0])
        rotated_half = torch.cat((-raw_query[..., 64:], raw_query[..., :64]), dim=-1)
        query = raw_query * cos + rotated_half * sin
        key_weights = self.w[:, 0].transpose(1, 2)[:, :, None, :, None]
        scaled_query = (query * key_weights).bfloat16().float()
        self.common_query = (scaled_query * self.activity.view(1, 4, 1, 1, 1)).sum(dim=1).contiguous()
        self.prefill_query = query
        try:
            super().pack(cache)
        finally:
            del self.common_query, self.prefill_query


def compare(ids, logits, ref_ids, ref_logits):
    bad = ids.ne(ref_ids).nonzero()
    first = int(bad[0, 1]) if len(bad) else 32
    # Positions through the first different token still have an identical input history.
    delta = logits[:, :first + 1].float() - ref_logits[:, :first + 1].float()
    return {
        "token_mismatch": len(bad),
        "first_mismatch": first if len(bad) else None,
        "max_logit_delta_on_common_history": float(delta.abs().max()),
        "logit_mismatches_on_common_history": int(delta.ne(0).sum()),
    }


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2" and torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    model = load()
    paths = sorted((base / "traces").glob("validation*_0.pt"))
    training = sorted((base / "traces").glob("train*_0.pt"))
    assert len(paths) == len(training) == 4
    counts = torch.cat([trace(p)["slots"] for p in training]).ge(0).sum(dim=0).float()
    counts[0] = 0
    activity = (counts / counts.sum()).cuda()
    adapters = {
        "factor_free": Fast(model, 1, 8192),
        "diagonal": Panel(model, 1, 8192, kind="late"),
        "native_common": NativePrefillPanel(model, 1, 8192, activity),
    }
    assert adapters["diagonal"].used == adapters["native_common"].used == 1088
    for adapter in adapters.values():
        adapter.capture()
    report(phase="setup", step=1, of=1)
    report(phase="parity", step=0, of=len(paths))
    counts = {name: 0 for name in adapters}
    forced = {}
    seen = 0
    for index, path in enumerate(paths):
        source = trace(path)
        prompt = source["prompt"].cuda()
        ref_ids, ref_cache, ref_log = native(model, prompt, keep=True)
        assert torch.equal(ref_ids, source["gen"]), f"Native sequence changed for {path.name}"
        ref_logits = torch.stack(ref_log, dim=1)
        del ref_cache, ref_log
        per_prompt = {}
        free_ids = None
        for name, adapter in adapters.items():
            ids, _, logits = adapter(prompt)
            result = compare(ids, logits, ref_ids, ref_logits)
            if name == "factor_free":
                free_ids = ids
            result["factor_free_mismatch"] = int(ids.ne(free_ids).sum())
            result["wave_ticks"] = adapter.ticks
            record("parity", trace=path.name, method=name, forced_recovery=False, **result)
            per_prompt[name] = result["token_mismatch"]
            counts[name] += result["token_mismatch"]
        if index == 0:
            for name in ("factor_free", "native_common"):
                adapter = adapters[name]
                ids, _, logits = adapter(prompt, force=True)
                result = compare(ids, logits, ref_ids, ref_logits)
                result["wave_ticks"] = adapter.ticks
                record("parity", trace=path.name, method=name, forced_recovery=True, **result)
                forced[name] = result["token_mismatch"]
        seen += ref_ids.numel()
        report(phase="parity", step=index + 1, of=len(paths), m=per_prompt)

    summary = {"evaluated_ids_per_path": seen, "greedy_mismatches": counts, "forced_recovery_mismatches": forced}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("SUMMARY", json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
