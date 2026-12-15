"""Fuse ordered stage minimum, cumulative gap and sticky fallback."""
import torch
import triton
import triton.language as tl

from guard_layout import guard_layout


@triton.jit
def _isnan(x):
    return (x.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000


@triton.jit
def _fused_guard(SCORES, GAP, REJECT, SIZE: tl.constexpr, INNER: tl.constexpr,
                 STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    address = (index // INNER) * STRIDE + (index % INNER)
    scores = tl.load(SCORES + address, mask=index < SIZE, other=float("inf"))
    nan = _isnan(scores)
    has_nan = tl.max(nan.to(tl.int32), axis=0) != 0
    stage_min = tl.min(tl.where(nan, float("inf"), scores), axis=0)
    prior = tl.load(GAP)
    combined = tl.minimum(prior, stage_min)
    tl.store(GAP, tl.where(has_nan | _isnan(prior), float("nan"), combined))
    stage_ok = ~has_nan & (stage_min > 256.0) & (stage_min < float("inf"))
    tl.store(REJECT, tl.load(REJECT) | ~stage_ok)


def update_guard(scores, gap, reject):
    size, inner, stride = guard_layout(scores.shape, scores.stride())
    _fused_guard[(1,)](scores, gap, reject, size, inner, stride, triton.next_power_of_2(size), num_warps=4)


def check_device_guard():
    """Probe the real CUDA reduction before either benchmark arm is timed."""
    cases = 0
    above = torch.nextafter(torch.tensor(256.0, device="cuda"), torch.tensor(float("inf"), device="cuda")).item()
    scenarios = (
        (above, 400.0, False),
        (256.0, 400.0, False),
        (float("inf"), 400.0, False),
        (-float("inf"), 400.0, False),
        (float("nan"), 400.0, False),
        (above, float("nan"), False),
        (above, 400.0, True),
        (0.0, -0.0, False),
    )
    for batch in (1, 4):
        scores = torch.empty((96, batch, 16), dtype=torch.float32, device="cuda")
        views = (
            scores.view(24,-1)[:,:batch*16],scores.view(24,-1)[:,:2*batch*16],
            scores.view(24,-1)[:,:3*batch*16],scores.view(24,-1),
            scores[1::2], scores[3::4], scores.view(24, 4, batch, 16)[:, :2],
            scores.view(24, 4, batch, 16)[:, 1:3], scores.view(24, 4, batch, 16)[:, 2:],
            scores[::2],
        )
        for view in views:
            for stage, prior, sticky in scenarios:
                # The excluded banks must not influence the reduction.
                scores.fill_(-float("inf"))
                view.fill_(float("inf"))
                view[(0,) * view.ndim] = stage
                previous = torch.tensor([prior], dtype=torch.float32, device="cuda")
                rejected = torch.tensor([sticky], dtype=torch.bool, device="cuda")
                minimum = view.amin()
                expected_gap = torch.minimum(previous, minimum)
                expected_reject = rejected | ~((minimum > 256) & minimum.isfinite())
                update_guard(view, previous, rejected)
                assert torch.equal((previous == expected_gap) | (previous.isnan() & expected_gap.isnan()),
                                   torch.ones_like(rejected))
                assert torch.equal(rejected, expected_reject)
                cases += 1
    return cases
