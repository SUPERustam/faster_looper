"""Fit and evaluate matched dense, direct, and first-pass-anchored projections."""
import torch
import torch.nn.functional as F


def rounded_delta(current, anchor):
    delta = current - anchor
    scale = delta.abs().amax(dim=-1, keepdim=True)
    safe_scale = torch.where(scale == 0, 1, scale)
    normalized = delta / safe_scale
    cutoff = normalized.square().mean(dim=-1, keepdim=True).sqrt() * torch.finfo(delta.dtype).eps
    return delta.masked_fill(normalized.abs() <= cutoff, 0)


def orthogonalize(samples, rank, pivot=False):
    """Two-pass Gram–Schmidt with factors and updates in the sample dtype."""
    work = samples.clone()
    basis = work.new_zeros((work.shape[0], rank))
    for index in range(rank):
        column = torch.argmax(work.norm(dim=0)) if pivot else index
        vector = work[:, column].clone()
        previous = basis[:, :index]
        if index:
            vector = vector - previous @ (previous.T @ vector)
        norm = vector.norm()
        vector = vector / torch.where(norm == 0, 1, norm)
        basis[:, index] = vector
        if index + 1 < rank:
            remaining = work if pivot else work[:, index + 1:]
            remaining.sub_(vector[:, None] * (vector @ remaining)[None, :])
        if pivot:
            work[:, column] = 0
    return basis


def power_basis(samples, rank):
    """Approximate ordered singular directions using two subspace iterations."""
    scale = samples.abs().amax()
    scaled = samples / torch.where(scale == 0, 1, scale)
    # Normalize both products to limit FP16 overflow, including on wide layers.
    scaled = scaled / scaled.shape[1] ** 0.5
    start = torch.randn(scaled.shape[1], rank, dtype=scaled.dtype, device=scaled.device)
    basis = orthogonalize(scaled @ start, rank)
    for _ in range(2):
        right = orthogonalize(scaled.T @ basis, rank)
        basis = orthogonalize(scaled @ right, rank)
    order = (basis.T @ scaled).norm(dim=1).argsort(descending=True)
    return basis[:, order]


def stacked_weight(mlp):
    return torch.cat((mlp.gate_proj.weight.float(), mlp.up_proj.weight.float()))


def project(x, factors, rank):
    left, right = factors
    return F.linear(F.linear(x, right[:rank]), left[:, :rank])


def moment(values, transform, device, block_size):
    width = values.shape[-1]
    result = torch.zeros((width, width), device=device, dtype=torch.float32)
    rows = 0
    for start in range(0, len(values), block_size):
        z = transform(values[start:start + block_size], device)
        result.addmm_(z.T, z)
        rows += len(z)
    return result / rows


def transformed_rows(values, device, arm, passes):
    # Copy the small slice out of the read-only, file-backed array.
    rows = torch.from_numpy(values.copy()).to(device, dtype=torch.float32)
    selected = rows[:, [p - 1 for p in passes]]
    if arm == "anchored":
        selected = selected - rows[:, :1]
    return selected.flatten(0, 1)


def fit_factors(weight, covariance, max_rank, objective, rcond):
    """Return left and right factors with ordered, nested rank prefixes."""
    s, u = torch.linalg.eigh(covariance)
    if objective == "pca":
        basis = u[:, -max_rank:].flip(1)
        return weight @ basis, basis.T.contiguous()

    # Minimize ||(W - A) C^(1/2)||_F on the retained support of C.
    # Work with (W R)^T (W R), where R = U sqrt(s), to avoid a tall SVD.
    keep = s > s[-1] * rcond
    s, u = s[keep], u[:, keep]
    if not s.numel():
        raise ValueError("No calibration directions survived the covariance cutoff")
    root = s.sqrt()
    weighted = weight @ (u * root)
    _, vectors = torch.linalg.eigh(weighted.T @ weighted)
    vectors = vectors[:, -max_rank:].flip(1)
    left = weighted @ vectors
    right = (vectors.T / root) @ u.T
    return left.contiguous(), right.contiguous()


def fit_model_dtype(weight, samples, max_rank, objective):
    """Fit factors in the model dtype using reduced-precision tensor operations."""
    if objective == "pca":
        basis = power_basis(samples.T, max_rank)
        return (weight @ basis).contiguous(), basis.T.contiguous()
    outputs = weight @ samples.T
    if objective == "skeleton":
        scale = outputs.abs().amax()
        basis = orthogonalize(outputs / torch.where(scale == 0, 1, scale), max_rank, pivot=True)
    elif objective == "weighted":
        basis = power_basis(outputs, max_rank)
    else:
        raise ValueError(f"Unknown calibration objective: {objective}")
    return basis.contiguous(), (basis.T @ weight).contiguous()


def trace_tensor(values, device, dtype):
    rows = torch.from_numpy(values.copy()).to(device)
    if rows.dtype == torch.uint16:
        return rows.view(dtype)
    return rows.to(dtype)


def projection_errors(weight, values, factors, ranks, device, block_size, round_deltas=False):
    observations = {}
    for start in range(0, len(values), block_size):
        x = trace_tensor(values[start:start + block_size], device, weight.dtype)
        anchor_x = x[:, 0]
        anchor_y = F.linear(anchor_x, weight)
        for pass_index in range(1, x.shape[1]):
            actual_x = x[:, pass_index]
            truth = F.linear(actual_x, weight)
            signal = truth.float().square().sum(-1)
            approximations = [
                ("dense", 0, truth),
                ("anchor", 0, anchor_y),
            ]
            for name in ("direct", "anchored"):
                z = actual_x
                if name == "anchored":
                    z = rounded_delta(actual_x, anchor_x) if round_deltas else actual_x - anchor_x
                left, right = factors[name]
                coefficients = F.linear(z, right)
                support_rank = right.shape[0]
                for rank in ranks:
                    effective_rank = min(rank, support_rank)
                    estimate = F.linear(coefficients[..., :effective_rank], left[:, :effective_rank])
                    if name == "anchored":
                        estimate = anchor_y + estimate
                    approximations.append((name, rank, estimate))
            for arm, rank, estimate in approximations:
                residual = (estimate.float() - truth.float()).square().sum(-1)
                observations.setdefault((pass_index + 1, arm, rank), []).append(
                    torch.stack((residual, signal), dim=1)
                )

    for (pass_number, arm, rank), batches in observations.items():
        error, signal = torch.cat(batches).T
        rel = (error / signal.clamp_min(1e-20)).sqrt()
        effective = min(rank, factors[arm][1].shape[0]) if rank else 0
        yield {
            "pass": pass_number, "arm": arm, "rank": rank, "effective_rank": effective,
            "rows": rel.numel(),
            "relative_rms": (error.sum() / signal.sum().clamp_min(1e-20)).sqrt().item(),
            "mean_relative_l2": rel.mean().item(),
            "p95_relative_l2": rel.quantile(0.95).item(),
            "p99_relative_l2": rel.quantile(0.99).item(),
        }
