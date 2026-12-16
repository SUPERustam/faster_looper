"""Scoped instrumentation for the pinned Ouro decoder."""
import hashlib
from types import MethodType
from contextlib import ExitStack, contextmanager

import torch

from projection import project, rounded_delta

MODEL_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
WEIGHT_SHA256 = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
CODE_BLOBS = {
    "config.json": "3c30cf9918b3a881cc2d020f490deb01b75556a8",
    "configuration_ouro.py": "ed783160ba1a64292bb0b060bb0e2e920afbe3b2",
    "merges.txt": "69503b13f727ba3812b6803e97442a6de05ef5eb",
    "modeling_ouro.py": "daf1cc7b84d22cf67dd903528240590a407e2d84",
    "special_tokens_map.json": "b4ba320a61e7ea7943bd8d0a11666e53820af952",
    "tokenizer.json": "5046b313b3e16fa14cd3662ef70c105b08c92092",
    "tokenizer_config.json": "b5a0c01a64da3076bcbb3ea0251f57cf0c7af7d4",
    "vocab.json": "6a22c055228041f2f7b055686644c157cb5d21fc",
}


def load_model(path, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = path.resolve()
    for name, expected in CODE_BLOBS.items():
        body = (path / name).read_bytes()
        digest = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected checkpoint file revision: {path / name}")
    weights = path / "model.safetensors"
    with weights.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError(f"Unexpected weights: {weights}")

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=True,
        dtype=dtype, attn_implementation="sdpa",
    ).eval().to(device)
    model.early_exit_threshold = None
    model.early_exit_step = None
    if (model.model.total_ut_steps, len(model.model.layers), model.config.hidden_size,
        model.config.intermediate_size) != (4, 24, 2048, 5632):
        raise ValueError("Unexpected Ouro architecture")
    return model, tokenizer


def forward(model, ids, cache=None, readout_depth=4, attention_mask=None):
    return model(
        input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
        attention_mask=attention_mask, exit_at_step=readout_depth - 1, use_weighted_exit=False,
    )


@contextmanager
def dense_depth(model, depth):
    config = model.config
    original = model.model.total_ut_steps, config.total_ut_steps
    model.model.total_ut_steps = config.total_ut_steps = depth
    try:
        yield
    finally:
        model.model.total_ut_steps, config.total_ut_steps = original


class DecodeIntervention:
    """Hold only one decode call's anchors and traces, indexed by physical layer."""

    def __init__(self, model, layers, arm="dense", passes=(), rank=0, factors=None, trace=False, round_deltas=False):
        self.model = model
        self.layers = layers
        self.arm = arm
        self.passes = passes
        self.rank = rank
        self.factors = factors
        self.trace_enabled = trace
        self.round_deltas = round_deltas
        self.restore = ExitStack()

    def __enter__(self):
        try:
            for index in self.layers:
                layer = self.model.model.layers[index]
                if "forward" in vars(layer):
                    self.restore.callback(setattr, layer, "forward", layer.forward)
                else:
                    self.restore.callback(delattr, layer, "forward")
                layer.forward = MethodType(self.layer_forward(index), layer)
        except BaseException:
            self.restore.close()
            raise
        return self

    def __exit__(self, *exc):
        self.restore.close()

    def layer_forward(self, index):
        def forward_layer(layer, hidden_states, attention_mask=None, position_ids=None,
                          past_key_value=None, use_cache=False, cache_position=None,
                          position_embeddings=None, current_ut=0, loop_anchors=None,
                          loop_inputs=None, **kwargs):
            attention, _ = layer.self_attn(
                hidden_states=layer.input_layernorm(hidden_states),
                attention_mask=attention_mask, position_ids=position_ids,
                past_key_value=past_key_value, use_cache=use_cache, cache_position=cache_position,
                position_embeddings=position_embeddings, current_ut=current_ut, **kwargs,
            )
            residual = hidden_states + layer.input_layernorm_2(attention)
            x = layer.post_attention_layernorm(residual)
            pass_number = current_ut + 1
            if loop_inputs is not None:
                loop_inputs[index, pass_number] = x.detach()
            if loop_anchors is None or self.arm == "dense":
                y = layer.mlp(x)
            else:
                y = self.mlp_forward(index, layer.mlp, x, pass_number, loop_anchors)
            return residual + layer.post_attention_layernorm_2(y)
        return forward_layer

    @staticmethod
    def down(mlp, gate, up):
        return mlp.down_proj(mlp.act_fn(gate) * up)

    def mlp_forward(self, layer, mlp, x, pass_number, anchors):
        if pass_number == 1 and self.arm in ("anchor", "anchored", "exact"):
            gate, up = mlp.gate_proj(x), mlp.up_proj(x)
            anchors[layer] = (x, gate, up)
            return self.down(mlp, gate, up)
        if pass_number not in self.passes:
            return mlp(x)
        if self.arm == "direct":
            gate, up = project(x, self.factors[layer], self.rank).chunk(2, dim=-1)
        else:
            anchor, gate, up = anchors[layer]
            if self.arm == "exact":
                delta = x - anchor
                gate, up = gate + mlp.gate_proj(delta), up + mlp.up_proj(delta)
            if self.arm == "anchored" and self.rank > 0 and self.factors[layer][1].shape[0]:
                delta = rounded_delta(x, anchor) if self.round_deltas else x - anchor
                delta_gate, delta_up = project(delta, self.factors[layer], self.rank).chunk(2, dim=-1)
                gate, up = gate + delta_gate, up + delta_up
            if pass_number == self.passes[-1]:
                del anchors[layer]
        return self.down(mlp, gate, up)

    def decode(self, ids, cache):
        if ids.ndim != 2 or ids.shape[1] != 1 or cache is None:
            raise ValueError("Instrumentation requires exactly one new token per cached batch row")
        inputs = {} if self.trace_enabled else None
        result = self.model(
            input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
            exit_at_step=3, use_weighted_exit=False, loop_anchors={}, loop_inputs=inputs,
        )
        if inputs is None:
            return result
        trace = torch.stack([
            torch.stack([inputs[layer, p][:, 0] for p in range(1, 5)], dim=1)
            for layer in self.layers
        ])
        return result, trace
