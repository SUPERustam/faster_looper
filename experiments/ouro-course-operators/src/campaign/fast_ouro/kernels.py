"""Append one live slot. The rest of the final attention tile is disposable."""

import os
from .norms import cache_root

os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root() / "triton"))
os.environ.setdefault("TRITON_HOME", str(cache_root()))
import triton
import triton.language as tl


@triton.jit
def _bf(x):
    bits = x.to(tl.uint32, bitcast=True)
    up = (bits >> 16) & 1
    rounded = ((bits + 0x7FFF + up) >> 16) << 16
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _append(
    Q,
    K,
    V,
    KC,
    VC,
    SLOT,
    GAP,
    C,
    S,
    R,
    ORIGIN: tl.constexpr,
    LENGTH: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, 128)
    pos = tl.load(SLOT)
    q = tl.load(Q + row * 128 + d).to(tl.float32)
    k = tl.load(K + row * 128 + d)
    v = tl.load(V + row * 128 + d)
    perm = d ^ 64
    xp = tl.load(Q + row * 128 + perm).to(tl.float32)
    kp = tl.load(K + row * 128 + perm).to(tl.float32)
    c = tl.load(C + d).to(tl.float32)
    s = tl.load(S + d).to(tl.float32)
    q = _bf(_bf(q * c) + _bf(xp * s))
    k = _bf(_bf(k.to(tl.float32) * c) + _bf(kp * s))
    tl.store(R + row * 128 + d, q)
    start = row * LENGTH * 128
    anchor = tl.load(KC + start + d).to(tl.float32)
    ghost = q * (-1073741824.0)
    margin = tl.sum(q * (anchor - ghost), 0) * 0.08838834764831845
    # Reserve 2^-15 times the absolute sum for FP32 rounding and cancellation.
    radius = (
        tl.sum(tl.abs(q) * (tl.abs(anchor) + tl.abs(ghost)), 0) * 0.08838834764831845
    )
    tl.store(GAP + row, margin - 0.000030517578125 * radius)
    t = ORIGIN + tl.arange(0, N)
    dst = start + t[:, None] * 128 + d[None, :]
    tl.store(
        KC + dst,
        tl.where(t[:, None] == pos, k[None, :].to(tl.float32), ghost[None, :]),
        mask=(t[:, None] >= pos),
    )
    tl.store(VC + start + pos * 128 + d, v)


def append(q, k, v, keys, values, slot, gap, c, s, r, origin, n):
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert n in (16, 32, 64, 128)
    _append[(gap.numel(),)](
        q,
        k,
        v,
        keys,
        values,
        slot,
        gap,
        c,
        s,
        r,
        origin,
        keys.stride(1) // 128,
        n,
        num_warps=4,
        enable_fp_fusion=False,
    )


import torch


@triton.jit
def _lookup(G, U, Table, Y):
    off = tl.program_id(0) * 512 + tl.arange(0, 512)
    index = tl.load(G + off).to(tl.uint16, bitcast=True).to(tl.int32)
    a = tl.load(Table + index)
    x = tl.load(U + off)
    tl.store(Y + off, a.to(tl.float32) * x.to(tl.float32))


def lookup(g, u, table):
    assert g.is_contiguous() and u.is_contiguous()
    out = torch.empty_like(g)
    _lookup[(g.numel() // 512,)](g, u, table, out, num_warps=4)
    return out


def make():
    inputs = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    table = torch.nn.functional.silu(inputs)
    x = lookup(inputs, torch.ones_like(inputs), table)
    valid = inputs.isfinite()
    assert torch.equal(x[valid].view(torch.int16), table[valid].view(torch.int16))
    print("verified finite activation values", valid.sum().item())
    return table
