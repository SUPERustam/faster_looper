"""Decode with the note's cached orthogonal projector and paired INT4 controls."""
from contextlib import contextmanager, ExitStack

import torch
import torch.nn.functional as F

from ouro import DecodeIntervention, dense_depth, forward
from projection import stacked_weight


class PackedLinear(torch.nn.Module):
    """PyTorch CUDA groupwise affine INT4, with a BF16 activation/output path."""
    group = 128

    def __init__(self, linear):
        super().__init__()
        w = linear.weight.detach().float().reshape(linear.out_features, -1, self.group)
        scale = ((w.amax(2) - w.amin(2)) / 15).clamp_min(1e-8).bfloat16()
        zero = (w.amin(2) + 8 * scale.float()).bfloat16()
        q = ((w - zero.float()[:, :, None]) / scale.float()[:, :, None] + 8).round().clamp_(0, 15)
        q = q.reshape_as(linear.weight).to(torch.uint8)
        packed = torch.ops.aten._convert_weight_to_int4pack((q[:, ::2] << 4) | q[:, 1::2], 8)
        self.register_buffer("packed", packed)
        self.register_buffer("params", torch.stack((scale, zero), dim=-1).transpose(0, 1).contiguous())
        self.bias = linear.bias
        self.out_features = linear.out_features
        # The reconstructed weight is used only while fitting WB and checking the backend.
        self.reconstructed = ((q.float().reshape_as(w) - 8) * scale.float()[:, :, None]
                              + zero.float()[:, :, None]).reshape_as(linear.weight)

    def forward(self, x):
        y = torch.ops.aten._weight_int4pack_mm(x.reshape(-1, x.shape[-1]).contiguous(),
                                               self.packed, self.group, self.params)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features)


def pack_model(model):
    weights = []
    errors = []
    count = 0
    for layer in model.model.layers:
        gate_up = []
        for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                              (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for name in names:
                linear = getattr(parent, name)
                packed = PackedLinear(linear)
                sample = torch.randn(4, linear.in_features, device="cuda", dtype=torch.bfloat16)
                reference = F.linear(sample.float(), packed.reconstructed,
                                     None if linear.bias is None else linear.bias.float())
                relative = ((packed(sample).float() - reference).norm() / reference.norm()).item()
                if relative > .02:
                    raise RuntimeError(f"INT4 backend verification failed: {name} relative error {relative}")
                errors.append(relative)
                if name in ("gate_proj", "up_proj"):
                    gate_up.append(packed.reconstructed.cpu())
                del packed.reconstructed
                setattr(parent, name, packed)
                count += 1
        weights.append(torch.cat(gate_up))
    return weights, dict(packed_projections=count, group_size=128, max_kernel_relative_rms=max(errors))


class NoteDecode(DecodeIntervention):
    def mlp_forward(self, layer, mlp, x, pass_number, anchors):
        site = self.factors[layer]
        if pass_number == 1 and self.arm in ("cached", "delta"):
            gate, up = mlp.gate_proj(x), mlp.up_proj(x)
            first = torch.cat((gate, up), dim=-1)
            if self.arm == "delta":
                anchors[layer] = (x, first)
            else:
                anchors[layer] = {p: first - F.linear(F.linear(x, right), left)
                                  for p, (left, right) in site.items()}
            return self.down(mlp, gate, up)
        if pass_number not in site:
            return mlp(x)
        left, right = site[pass_number]
        if self.arm == "delta":
            anchor, first = anchors[layer]
            y = first + F.linear(F.linear(x - anchor, right), left)
        else:
            y = F.linear(F.linear(x, right), left)
            if self.arm == "cached":
                y = y + anchors[layer].pop(pass_number)
        return self.down(mlp, *y.chunk(2, dim=-1))


def make_factors(model, bases_dir, variants, override_weights=None):
    """Keep inactive factors on CPU, and compute WB outside measured decoding."""
    bank = {name: {} for name, mode, _, _, _ in variants if mode in ("cached", "delta", "direct")}
    parity = []
    for layer, block in enumerate(model.model.layers):
        w = stacked_weight(block.mlp) if override_weights is None else override_weights[layer].cuda()
        saved = torch.load(bases_dir / f"{layer:02}.pt", map_location="cpu", weights_only=True)
        shared = {}
        for name, mode, solver, passes, ranks in variants:
            if name not in bank:
                continue
            method = "direct" if mode == "direct" else "anchored"
            site = {}
            for p in passes:
                rank = ranks[layer, p] if isinstance(ranks, dict) else ranks
                if not rank:
                    continue
                key = (method, p, solver, rank)
                if key not in shared:
                    b = saved[key].cuda()
                    wb = w @ b
                    # Check the two equivalent correction formulas before BF16 deployment.
                    x, first = torch.randn(2, 1, w.shape[1], device="cuda")
                    exact = F.linear(first, w)
                    delta = exact + F.linear((x - first) @ b, wb)
                    cached = F.linear(x @ b, wb) + (exact - F.linear(first @ b, wb))
                    err = ((cached - delta).norm() / delta.norm()).item()
                    if err > 5e-5:
                        raise ValueError(f"Cached and delta expressions disagree: {err}")
                    parity.append(err)
                    shared[key] = (wb.bfloat16().cpu(), b.T.contiguous().bfloat16().cpu())
                site[p] = shared[key]
            if site:
                bank[name][layer] = site
    return bank, max(parity)


class FewerPasses:
    def __init__(self, model, depth):
        self.model, self.depth = model, depth

    def decode(self, ids, cache):
        return forward(self.model, ids, cache, readout_depth=self.depth)


@contextmanager
def variant(model, spec, bank):
    name, mode, _, passes, rank = spec
    depth = rank if mode == "depth" else 4
    with ExitStack() as stack:
        stack.enter_context(dense_depth(model, depth))
        if mode in ("native", "depth"):
            patch = FewerPasses(model, depth) if mode == "depth" else None
        elif mode == "anchor":
            patch = stack.enter_context(DecodeIntervention(model, range(24), "anchor", passes))
        else:
            factors = {layer: {p: (l.cuda(), r.cuda()) for p, (l, r) in site.items()}
                       for layer, site in bank[name].items()}
            patch = stack.enter_context(NoteDecode(model, tuple(factors), mode, passes, factors=factors))
        yield depth, patch
