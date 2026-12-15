"""Query-dependent suppression of the unused suffix of a single attention tile."""

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from types import MethodType
import torch
from torch.nn.functional import linear, scaled_dot_product_attention as sdpa
from .kernels import append, make, lookup
from .norms import rms, both
from .model import forward


@dataclass
class Capture:
    graph: torch.cuda.CUDAGraph
    slot: torch.Tensor
    logits: torch.Tensor
    gap: torch.Tensor
    tokens: torch.Tensor
    generated: torch.Tensor
    reject: torch.Tensor
    keepalive: tuple


@contextmanager
def ordered_prefill(m, rows):
    # Scope overrides to this dedicated model only. Small prompt batches stay native.
    if rows < 128:
        yield
        return

    def normalized(self, x):
        return rms(x, self.weight)

    changed = []
    try:
        for module in m.model.modules():
            if type(module) is type(m.model.norm):
                if "forward" in vars(module) or m.config.rms_norm_eps != 1e-6:
                    raise RuntimeError("Expected unmodified Ouro RMS layers")
                module.forward = MethodType(normalized, module)
                changed.append(module)
        yield
    finally:
        for module in changed:
            del module.forward


def operators(m):
    ops = []
    for l in m.model.layers:
        a = l.self_attn
        ops.append(
            tuple(
                x.weight
                for x in [
                    l.input_layernorm,
                    a.q_proj,
                    a.k_proj,
                    a.v_proj,
                    a.o_proj,
                    l.input_layernorm_2,
                    l.post_attention_layernorm,
                    l.mlp.gate_proj,
                    l.mlp.up_proj,
                    l.mlp.down_proj,
                    l.post_attention_layernorm_2,
                ]
            )
        )
    return ops


def pack(m):
    """Call once on an inference-only model, before any CUDA graph capture."""
    if hasattr(m, "row_views"):
        return
    rows = []
    for layer in m.model.layers:
        a = layer.self_attn
        b = layer.mlp
        pair = []
        for parts in ((a.q_proj, a.k_proj, a.v_proj), (b.gate_proj, b.up_proj)):
            joint = torch.cat([p.weight for p in parts])
            for p, panel in zip(parts, joint.chunk(len(parts), 0)):
                assert torch.equal(panel, p.weight)
                p.weight.set_(panel)
            pair.append(joint)
        rows.append(pair)
    m.row_views = rows


def build(m, batch, origin, n, slab):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dev = "cuda"
        dtype = torch.bfloat16
        cap = origin + n
        ops = operators(m)
        if not hasattr(m, "gate_table"):
            m.gate_table = make()
        L = len(ops)
        storage = slab[:, :, :, :, :cap]
        co = torch.ones(1, 1, 1, 128, device=dev, dtype=dtype)
        si = torch.zeros_like(co)
        slot = torch.tensor([origin], device=dev)
        scores = torch.empty(4 * L, batch, 16, device=dev, dtype=torch.float32)
        tokens = torch.zeros(batch, 1, device=dev, dtype=torch.long)
        generated = torch.empty((batch, n), device=dev, dtype=torch.long)
        reject = torch.zeros(1, device=dev, dtype=torch.bool)

        def body():
            h = m.model.embed_tokens(tokens)
            c, s = m.model.rotary_emb(h, slot[None])
            co.copy_(c[:, None])
            si.copy_(s[:, None])
            si[..., :64].neg_()
            for j in range(4 * L):
                i = j % L
                w, q, k, v, o, b, d, g, u, z, f = ops[i]
                if i == 0:
                    a = rms(h, w)
                if batch == 1:
                    Q, K, V = linear(a, m.row_views[i][0]).chunk(3, -1)
                else:
                    Q, K, V = linear(a, q), linear(a, k), linear(a, v)
                Q, K, V = [
                    t.reshape(batch, 1, 16, 128).transpose(1, 2) for t in (Q, K, V)
                ]
                R = torch.empty_like(Q)
                keys, values = storage[0, j], storage[1, j]
                append(Q, K, V, keys, values, slot, scores[j], co, si, R, origin, n)
                Q = R
                a = sdpa(Q, keys, values, scale=128**-0.5, enable_gqa=True)
                h, y = both(
                    linear(a.transpose(1, 2).contiguous().view_as(h), o), b, h, d
                )
                gate, up = (
                    linear(y, m.row_views[i][1]).chunk(2, -1)
                    if batch == 1
                    else (linear(y, g), linear(y, u))
                )
                h, a = both(
                    linear(lookup(gate, up, m.gate_table), z),
                    f,
                    h,
                    m.model.norm.weight if i == L - 1 else ops[i + 1][0],
                )
                if i == L - 1:
                    h = a
            gap = scores.amin()
            logits = m.lm_head(h)
            tokens.copy_(logits.argmax(-1))
            generated.index_copy_(1, slot - origin, tokens)
            reject.logical_or_(~((gap > 256) & gap.isfinite()))
            slot.add_(1)
            return logits, gap

        body()
        slot.fill_(origin)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            logits, gap = body()
    torch.cuda.current_stream().wait_stream(stream)
    return Capture(
        graph, slot, logits, gap, tokens, generated, reject, (storage, co, si, scores)
    )


def write_prefix(m, ids, storage):
    b, c = ids.shape
    cachecls = sys.modules[type(m.model).__module__].UniversalTransformerCache
    cache = cachecls(4 * len(m.model.layers))

    def update(key_states, value_states, layer_idx, cache_kwargs=None):
        assert layer_idx == len(cache.key_cache)
        for t, bank, dst in zip(
            (key_states, value_states), storage, (cache.key_cache, cache.value_cache)
        ):
            a = bank[layer_idx, :, :, :c]
            a.copy_(t)
            dst.append(a)
        cache._seen_tokens = c
        # Preserve native SDPA prefill strides.
        return key_states, value_states

    cache.update = update
    try:
        with ordered_prefill(m, b * c):
            result = forward(m, ids, cache, 4)
    finally:
        del cache.update
    assert result.past_key_values is cache and len(cache.key_cache) == 4 * len(
        m.model.layers
    )
    return cache


class Decoder:
    """Greedy BF16 decoding on one dedicated inference model and CUDA stream.

    Supply prompt IDs including the last input token. The live cache is valid
    until the next request or warm call on this instance. Outputs are owned by
    the caller. No padding or EOS stopping is applied.
    """

    @torch.inference_mode()
    def __init__(self, m, batch, capacity, tile=128):
        if batch not in (1, 4, 8) or capacity < 1 or tile not in (32, 64, 128):
            raise ValueError(
                "Expected batch 1, 4 or 8, positive capacity, and tile size 32, 64 or 128"
            )
        capacity = (capacity + tile - 1) // tile * tile
        if (
            not torch.__version__.startswith("2.10.0")
            or "H100" not in torch.cuda.get_device_name()
        ):
            raise RuntimeError(
                "This experimental decoder has been checked only on PyTorch 2.10.0 and H100"
            )
        if (
            m.training
            or next(m.parameters()).dtype != torch.bfloat16
            or m.model.total_ut_steps != 4
        ):
            raise ValueError(
                "Use the pinned BF16 model in eval mode and four-pass configuration"
            )
        if (
            len(m.model.layers) not in (24, 48)
            or m.config.hidden_size != 2048
            or m.config.intermediate_size != 5632
        ):
            raise ValueError("Unexpected Ouro architecture")
        if capacity > m.config.max_position_embeddings:
            raise ValueError("Capacity exceeds the checkpoint context window")
        if next(m.parameters()).device != torch.device(
            "cuda", torch.cuda.current_device()
        ):
            raise ValueError("Move the entire model to the current GPU before capture")
        self.stream = torch.cuda.current_stream()
        self.m = m
        self.batch = batch
        self.tile = tile
        self.cap = capacity
        self.graphs = {}
        self.slab = torch.zeros(
            2,
            4 * len(m.model.layers),
            batch,
            16,
            capacity,
            128,
            device="cuda",
            dtype=torch.bfloat16,
        )
        self.fallbacks = 0
        self.builds = 0
        pack(m)

    @torch.inference_mode()
    def warm(self, c, n):
        """Capture missing tiles. c counts prefilled tokens, excluding the last input."""
        if c < 1 or n <= 0 or c + n > self.cap:
            raise ValueError("Need at least one prefill token and capacity for c+n")
        if self.stream != torch.cuda.current_stream():
            raise RuntimeError("Use the stream on which Decoder was created")
        for start in range(c // self.tile * self.tile, c + n, self.tile):
            if start not in self.graphs:
                self.graphs[start] = build(
                    self.m, self.batch, start, self.tile, self.slab
                )
                self.builds += 1

    @torch.inference_mode()
    def request(self, ids, n):
        b, t = ids.shape
        c = t - 1
        if b != self.batch or ids.dtype != torch.long or ids.device != self.slab.device:
            raise ValueError("Expected CUDA long prompt IDs for the configured batch")
        self.warm(c, n)
        end = ((c + n + self.tile - 1) // self.tile) * self.tile
        # Clear old inactive values before prefill. Keys are overwritten on every replay.
        self.slab[1, :, :, :, c:end].zero_()
        cache = write_prefix(self.m, ids[:, :c], self.slab)
        pos = c
        pieces = []
        x = ids[:, c:]
        failed = False
        self.last_logits = None
        while pos < c + n:
            start = pos // self.tile * self.tile
            take = min(start + self.tile, c + n) - pos
            g = self.graphs[start]
            graph, slot = g.graph, g.slot
            tokens, generated, reject = g.tokens, g.generated, g.reject
            slot.fill_(pos)
            tokens.copy_(x)
            reject.zero_()
            for _ in range(take):
                graph.replay()
            if reject.item():
                failed = True
                break
            pieces.append(generated[:, pos - start : pos - start + take])
            x = tokens
            pos += take
        if failed:
            self.fallbacks += 1
            x = ids[:, c:]
            pieces = []
            for _ in range(n):
                self.last_logits = forward(self.m, x, cache, 4).logits
                x = self.last_logits.argmax(-1)
                pieces.append(x)
            return torch.cat(pieces, 1), cache
        self.last_logits = g.logits
        for dst, source in zip(self.slab, [cache.key_cache, cache.value_cache]):
            source[:] = list(dst[:, :, :, :pos].unbind(0))
        cache._seen_tokens = pos
        return torch.cat(pieces, 1), cache
