"""Arnoldi with two orthogonalization sweeps and causal-prefix restriction.

The short H3 study used sequential dot products. The longer H2 sweep used
batched matrix products and numerical breakdown checks. Keep the two original
reduction orders to match the recorded FP32 experiments.
"""

import torch
from model import one_pass
from torch.nn.attention import SDPBackend, sdpa_kernel


def norm(x):
    return torch.linalg.vector_norm(x.flatten(1), dim=1)


def inner(a, b):
    return (a * b).flatten(1).sum(1)[:, None, None]


def basis_at(smooth, x, seed, mask, params, k):
    scale = norm(seed)[:, None, None]
    q = seed / scale.clamp_min(1e-30)
    basis = [q]
    with sdpa_kernel(SDPBackend.MATH):
        for _ in range(k - 1):
            _, w = torch.func.jvp(lambda h: one_pass(smooth, h, params), (x,), (q,))
            w = w * mask
            for _ in range(2):
                for v in basis:
                    w -= inner(w, v) * v
            q = w / norm(w).clamp_min(1e-30)[:, None, None]
            basis.append(q)
    return basis, scale


TOL = 1e-6


def arnoldi(apply, seed, mask, k):
    batch, seq, width = seed.shape
    basis = seed.new_zeros(batch, k, seq * width)
    flattened = seed.flatten(1)
    scale = flattened.norm(dim=1)
    active = scale > 0
    q = flattened / scale.clamp_min(1e-30)[:, None]
    dims = active.long()
    with sdpa_kernel(SDPBackend.MATH):
        for j in range(k):
            basis[:, j] = q
            if j + 1 == k or not active.any():
                break
            w = (apply(q.view_as(seed)) * mask).flatten(1)
            raw_norm = w.norm(dim=1)
            previous = basis[:, : j + 1]
            for _ in range(2):
                h = torch.bmm(previous, w.unsqueeze(-1))
                w -= torch.bmm(h.transpose(1, 2), previous).squeeze(1)
            residual = w.norm(dim=1)
            active = active & (residual > TOL * raw_norm) & (residual > 1e-25)
            dims += active.long()
            q = torch.where(active[:, None], w / residual.clamp_min(1e-30)[:, None], 0)
    return basis.view(batch, k, seq, width), dims


def restricted(basis, dims, scored):
    # Reorthonormalize the nested spaces at each scored causal prefix; a longer
    # continuation must never supply its normalization or projection coefficients.
    k = basis.shape[1]
    b, t = scored.nonzero(as_tuple=True)
    a = basis.permute(0, 2, 1, 3)
    gram = (a @ a.transpose(-1, -2)).double().cumsum(1)[b, t]
    ix = torch.arange(k, device=a.device)
    dim = dims[b]
    eye = torch.eye(k, dtype=gram.dtype, device=a.device)

    def factor(dim):
        active = ix[None, :] < dim[:, None]
        masked = torch.where(active[:, :, None] & active[:, None, :], gram, eye)
        return torch.linalg.cholesky_ex(masked)

    L, info = factor(dim)
    piv = L.diagonal(dim1=-2, dim2=-1)
    short = torch.where((piv <= TOL) | (piv.isnan()), ix, k).amin(1)
    dim = torch.minimum(dim, torch.minimum(torch.where(info > 0, info - 1, k), short))
    L, info = factor(dim)
    if torch.any(info):
        raise RuntimeError("Unable to factor leading independent prefix columns")
    active = ix[None, :] < dim[:, None]
    last = torch.linalg.solve_triangular(L.float(), a[b, t], upper=False) * active[:, :, None]
    return b, t, L, active, last
