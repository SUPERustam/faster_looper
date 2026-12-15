"""Screen split-local affine moments and recurrent residual factors at equal reads."""
import math

import torch

from quartz_screen import (
    BULK, DIM, N, T, Reads, bf, block_diagonal, eig, evaluate, metric_transforms,
    private_blocks, read, report, split, stacked, statistics, write,
)

LATE = (1, 2, 3)
BLOCK = 256
HEADS = (0, 1, 6, 7, 14, 15, 22, 23, 30, 31, 46, 47)
ARMS = {
    "global_mean": ("global", "shared"),
    "split_mean": ("mean", "shared"),
    "split_affine": ("affine", "shared"),
    "shuffled_affine": ("shuffled", "shared"),
    "same_token_mean_private": ("mean", "anchor"),
    "independent": ("mean", "independent"),
}
TARGETS = (0.80, 0.85, 0.90)
RANK_TILE = 8


class Moments:
    def __init__(self, device):
        windows = [(max(start, BULK.start) - BULK.start, min(start + BLOCK, BULK.stop) - BULK.start)
                   for start in range(0, N, BLOCK)]
        generator = torch.Generator().manual_seed(16003)
        self.windows = []
        for begin, end in windows:
            slope = torch.arange(end - begin, dtype=torch.float32)
            slope -= slope.mean()
            slope /= slope.abs().max()
            shuffled = slope[torch.randperm(len(slope), generator=generator)]
            self.windows.append((slice(begin, end), slope.to(device), shuffled.to(device)))

    def separate(self, matrix, kind):
        if kind == "global":
            trend = bf(matrix.mean(-2, keepdim=True))
            return matrix - trend, trend
        trend = torch.empty_like(matrix)
        for window, slope, shuffled in self.windows:
            rows = matrix[..., window, :]
            intercept = bf(rows.mean(-2, keepdim=True))
            if kind == "mean":
                trend[..., window, :] = intercept
                continue
            axis = slope if kind == "affine" else shuffled
            basis = axis[None, None, :, None]
            coefficient = bf(((rows - intercept) * basis).sum(-2, keepdim=True) / axis.square().sum())
            trend[..., window, :] = intercept + basis * coefficient
        return matrix - trend, trend


def arm_rank_cost(reads, mode, rank, separate=False):
    moments, factor = ARMS[mode]
    active = sum(reads.counts[p] for p in LATE)
    union = active if separate else reads.groups[LATE]
    moment_count = {"global": 1, "mean": N // BLOCK, "affine": 2 * N // BLOCK,
                    "shuffled": 2 * N // BLOCK}[moments]
    full = (reads.counts[0] * T + reads.side) * DIM
    stored_moments = active * DIM * moment_count
    coeff = T * (union if factor == "shared" else active) * rank
    decoders = active * DIM * rank
    anchor = T * union * DIM if factor == "anchor" else 0
    return 4 * (full + stored_moments + coeff + decoders + anchor)


def ranks_for(reads, mode):
    base = arm_rank_cost(reads, mode, 0)
    unit = arm_rank_cost(reads, mode, 1) - base
    limit = 3 * DIM if ARMS[mode][1] == "shared" else DIM
    ranks = set()
    for target in TARGETS:
        centered = math.floor((target * reads.full - base) / (unit * RANK_TILE)) * RANK_TILE
        for offset in (-RANK_TILE, 0, RANK_TILE, 2 * RANK_TILE):
            ranks.add(min(limit, max(0, centered + offset)))
    return sorted(ranks)


def prepare(momentizer, matrix, kind, factor):
    residual, trend = momentizer.separate(matrix[:, 1:, BULK], kind)
    if factor == "anchor":
        anchor = bf(residual.mean(1, keepdim=True))
        residual = residual - anchor
        trend = trend + anchor
    return residual, trend


def gram(matrix):
    rows = stacked(matrix)
    return rows.mT @ rows / T


def fit_bases(train_grams, transforms):
    output = {}
    for mode, (_, factor) in ARMS.items():
        bases = []
        for gram_matrix, transform in zip(train_grams[mode], transforms):
            weights = block_diagonal(transform)
            weighted = weights @ gram_matrix @ weights
            if factor != "shared":
                weighted = private_blocks(weighted)
            bases.append(eig(weighted)[1])
        output[mode] = bases
    return output


def decode(matrix, residual, trend, basis, root, inverse, rank, factor):
    result = matrix.clone()
    if rank == 0:
        result[:, 1:, BULK] = trend
        return result
    weighted = residual @ root
    common = basis[..., :rank]
    if factor == "shared":
        coeff = bf(stacked(weighted) @ common)
        decoder = bf(split(common.mT, len(LATE)) @ inverse)
        detail = coeff.unsqueeze(1) @ decoder
    else:
        coeff = bf(weighted @ common)
        detail = coeff @ bf(common.mT @ inverse)
    result[:, 1:, BULK] = trend + detail
    assert torch.equal(result[:, 0], matrix[:, 0])
    assert torch.equal(result[..., :BULK.start, :], matrix[..., :BULK.start, :])
    assert torch.equal(result[..., BULK.stop:, :], matrix[..., BULK.stop:, :])
    return result


def filtered(label, device):
    trace = read(label, device)
    for name in ("q", "k", "v", "y"):
        trace[name] = trace[name][list(HEADS)]
    trace["heads"] = trace["heads"].flatten()[list(HEADS)]
    return trace


@torch.inference_mode()
def main():
    device = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    momentizer = Moments(device)
    train_grams = {name: [] for name in ARMS}
    native_stats, slots = [], []
    head_ids = None
    report(phase="calibrate", step=0, of=4)
    for j in range(4):
        trace = filtered(f"train{j}_0", device)
        if head_ids is None:
            head_ids = trace["heads"]
        assert torch.equal(head_ids, trace["heads"])
        matrices = trace["k"], trace["v"]
        for mode, (kind, factor) in ARMS.items():
            train_grams[mode].append([gram(prepare(momentizer, x, kind, factor)[0]) for x in matrices])
        _, key_metric, value_metric = statistics(trace)
        native_stats.append((key_metric, value_metric))
        slots.append(trace["slots"])
        report(step=j+1)

    train_reads = Reads(torch.cat(slots))
    freq = torch.tensor(train_reads.counts, device=device) / train_reads.active
    root, inverse = metric_transforms(
        torch.stack([item[0] for item in native_stats]).mean(0),
        torch.stack([item[1] for item in native_stats]).mean(0), freq,
    )
    root, inverse = [x[:, 1:] for x in root], [x[:, 1:] for x in inverse]
    grams = {mode: [torch.stack(axis).mean(0) for axis in zip(*prompts)]
             for mode, prompts in train_grams.items()}
    models = fit_bases(grams, root)
    ranks = {mode: ranks_for(train_reads, mode) for mode in ARMS}
    write("settings", dict(head_rows=HEADS, head_ids=head_ids.tolist(), ranks=ranks, targets=TARGETS,
                           full_train=train_reads.full, block=BLOCK,
                           train_bytes={mode: {rank: arm_rank_cost(train_reads, mode, rank)
                                               for rank in ranks[mode]} for mode in ARMS}))

    report(phase="evaluate", step=0, of=4)
    for j in range(4):
        trace = filtered(f"validation{j}_0", device)
        assert torch.equal(head_ids, trace["heads"])
        reads = Reads(trace["slots"])
        reference = trace["y"]
        write("reference", dict(j=j, full=reads.full, denominator=reference.square().sum((-1,-2)).tolist()))
        for mode, (kind, factor) in ARMS.items():
            matrices = trace["k"], trace["v"]
            prepared = [prepare(momentizer, x, kind, factor) for x in matrices]
            for rank in ranks[mode]:
                key, value = [
                    decode(x, *moments, basis, transform, undo, rank, factor)
                    for x, moments, basis, transform, undo in zip(matrices, prepared, models[mode], root, inverse)
                ]
                error = evaluate(trace, key, value, reference)
                write("screen", dict(j=j, mode=mode, rank=rank, price=arm_rank_cost(reads, mode, rank),
                                     separate=arm_rank_cost(reads, mode, rank, True), error=error))
            print(f"validation{j}_0 {mode} ranks={ranks[mode]}", flush=True)
        report(step=j+1)


if __name__ == "__main__":
    main()
