"""Attention-output diagnostic for union-priced recurrent KV factors."""
import itertools
import json
import math
import os
from pathlib import Path

import torch

BASE = Path(os.environ["BASE"])
OUT = Path(os.environ["OUT"])
PASSES = tuple(range(4))
DIM = 128
N = 8192
T = N - 64
BULK = slice(8, N - 56)
TILE = 8
RANKS = range(56, 129, TILE)


def report(**fields):
    print("::orx:: " + json.dumps(fields), flush=True)


def write(name, fields):
    with (OUT / (name + ".jsonl")).open("a") as out:
        out.write(json.dumps(fields, allow_nan=False) + "\n")


def partitions(items):
    if not items:
        yield ()
        return
    first, *rest = items
    for partition in partitions(rest):
        yield ((first,), *partition)
        for i, group in enumerate(partition):
            yield ((first, *group), *partition[:i], *partition[i + 1:])


def bf(x):
    return x.bfloat16().float()


def stacked(x):
    return x.transpose(-3, -2).flatten(-2)


def split(x, count):
    return x.unflatten(-1, (count, DIM)).transpose(-3, -2)


def read(label, device):
    trace = torch.load(BASE / "traces" / (label + ".pt"), mmap=True, weights_only=True)
    assert trace["prompt"].shape == (1, N)
    return {name: trace[name].to(device, dtype=torch.float32) for name in ("q", "k", "v", "y")} | {
        "slots": trace["slots"], "heads": trace["heads"], "start": trace["start"],
    }


def probabilities(q, k):
    mask = torch.arange(k.size(-2), device=k.device)[None, :] <= torch.arange(N, N + q.size(-2), device=k.device)[:, None]
    return (q @ k.mT / math.sqrt(DIM)).masked_fill(~mask, -torch.inf).softmax(-1)


def centered(x):
    rows = x[..., BULK, :]
    mean = bf(rows.mean(-2, keepdim=True))
    return rows - mean, mean


def statistics(trace):
    q, k, v = (trace[key] for key in ("q", "k", "v"))
    p = probabilities(q, k)
    y = p @ v
    p2 = p[..., BULK].square()
    v_bulk = v[..., BULK, :]
    distance = (y.square().sum(-1, keepdim=True) + v_bulk.square().sum(-1).unsqueeze(-2) - 2 * y @ v_bulk.mT).clamp_min(0)
    q_weight = (p2 * distance).sum(-1) / (DIM * T * q.size(-2))
    metric = q.mT @ (q * q_weight.unsqueeze(-1))
    value_weight = p2.sum((-2, -1)) / (T * q.size(-2))
    grams = [stacked(centered(x)[0]) for x in (k, v)]
    return [x.mT @ x / T for x in grams], metric, value_weight


def eig(matrix):
    e, u = torch.linalg.eigh((matrix + matrix.mT) * 0.5)
    return e.flip(-1).clamp_min(0), u.flip(-1).contiguous()


def block_diagonal(blocks):
    count = blocks.size(1)
    eye = torch.eye(count, dtype=blocks.dtype, device=blocks.device)
    return torch.einsum("haij,ab->haibj", blocks, eye).reshape(-1, count * DIM, count * DIM)


def metric_transforms(k_metric, v_weight, freq):
    ek, uk = eig(k_metric * freq[:, None, None])
    ek = ek + (ek.mean(-1, keepdim=True) * 1e-2).clamp_min(1e-12)
    ev = (v_weight * freq).clamp_min(1e-12).sqrt()[..., None, None]
    identity = torch.eye(DIM, device=ek.device)
    root = [(uk * ek.sqrt().unsqueeze(-2)) @ uk.mT, ev * identity]
    inverse = [(uk * ek.rsqrt().unsqueeze(-2)) @ uk.mT, identity / ev]
    return root, inverse


def take_group(gram, group):
    index = torch.cat([torch.arange(i * DIM, (i + 1) * DIM, device=gram.device) for i in group])
    return gram.index_select(-2, index).index_select(-1, index)


def private_blocks(residual):
    count = residual.size(-1) // DIM
    return torch.stack([residual[..., i * DIM:(i + 1) * DIM, i * DIM:(i + 1) * DIM] for i in range(count)], dim=1)


class Basis:
    def __init__(self, grams, transforms, output_transforms):
        self.encoding = transforms
        self.decoding = output_transforms
        self.grams = [block_diagonal(b) @ g @ block_diagonal(b) for b, g in zip(transforms, grams)]
        self.groups = {}
        self.residuals = {}

    def shared(self, group):
        if group not in self.groups:
            self.groups[group] = [eig(take_group(g, group)) for g in self.grams]
        return self.groups[group]

    def private(self, group, rank):
        key = group, rank
        if key not in self.residuals:
            result = []
            for spectrum, basis in self.shared(group):
                tail = basis[..., rank:]
                residual = (tail * spectrum[..., None, rank:]) @ tail.mT
                result.append(eig(private_blocks(residual)))
            self.residuals[key] = result
        return self.residuals[key]

    def loss(self, config):
        return sum(
            sum(float(spectrum[..., private_rank:].sum()) for spectrum, _ in self.private(group, rank))
            if private_rank else
            sum(float(spectrum[..., rank:].sum()) for spectrum, _ in self.shared(group))
            for group, rank, private_rank in config
        )

    def encode_decode(self, x, axis, config):
        rows, mean = centered(x)
        weighted = rows @ self.encoding[axis]
        restored = torch.empty_like(rows)
        for group, rank, private_rank in config:
            decoder_transform = self.decoding[axis][:, group]
            current = weighted[:, group]
            _, basis = self.shared(group)[axis]
            common = basis[..., :rank]
            coefficients = bf(stacked(current) @ common)
            shared_decoder = bf(split(common.mT, len(group)) @ decoder_transform)
            decoded = coefficients.unsqueeze(1) @ shared_decoder
            if private_rank:
                _, pb = self.private(group, rank)[axis]
                pb = pb[..., :private_rank]
                residual = current - decoded @ self.encoding[axis][:, group]
                decoded = decoded + bf(residual @ pb) @ bf(pb.mT @ decoder_transform)
            restored[:, group] = decoded
        result = x.clone()
        result[..., BULK, :] = restored + mean
        return result


def mean_bases(grams):
    contrast = torch.eye(4, device=grams[0].device) - 0.25
    remove_mean = torch.kron(contrast, torch.eye(DIM, device=grams[0].device))
    return [eig(private_blocks(remove_mean @ g @ remove_mean))[1] for g in grams]


def mean_codec(x, basis, rank):
    rows, mean = centered(x)
    anchor = bf(rows.mean(dim=1, keepdim=True))
    basis = basis[..., :rank]
    result = x.clone()
    result[..., BULK, :] = anchor + bf((rows - anchor) @ basis) @ bf(basis.mT) + mean
    return result


class Reads:
    def __init__(self, slots):
        active = slots >= 0
        self.counts = active.sum(0).tolist()
        self.groups = {
            group: int(active[:, group].any(-1).sum())
            for length in range(1, 5) for group in itertools.combinations(PASSES, length)
        }
        self.active = sum(self.counts)
        self.side = int((slots[active] + 65).sum())
        self.full = 4 * (self.active * T + self.side) * DIM

    def group(self, group, rank, private, separate=False):
        a = sum(self.counts[i] for i in group)
        u = a if separate else self.groups[group]
        return T * (u * rank + a * private) + DIM * a * (rank + private)

    def cost(self, config, separate=False, mean=False):
        overhead = (self.side + self.active) * DIM
        if mean:
            coeff = T * self.groups[PASSES] * DIM
            private = self.active * (T + DIM) * config
            return 4 * (overhead + coeff + private)
        return 4 * (overhead + sum(self.group(g, s, p, separate) for g, s, p in config))


def tile_floor(rank):
    return TILE * (int(rank) // TILE)


def select(basis, reads, rank, separate=False):
    candidates = []
    for part in partitions(PASSES):
        for fraction in (0.25, 0.50, 0.75, 1.0):
            config = []
            for group in part:
                if len(group) == 1:
                    config.append((group, rank, 0))
                    continue
                a = sum(reads.counts[i] for i in group)
                private = tile_floor(rank * (1 - fraction))
                shared = tile_floor(a * (rank - private) * (T + DIM) / reads.group(group, 1, 0, separate))
                config.append((group, min(shared, len(group) * DIM), private))
            candidates.append(tuple(config))
    # Prefer the cheaper plan in the event of exact proxy ties.
    return min(set(candidates), key=lambda x: (basis.loss(x), reads.cost(x, separate), x))


def evaluate(trace, key, value, reference):
    predicted = probabilities(trace["q"], key) @ value
    error = (predicted - reference).square().sum((-1, -2))
    return error.cpu().tolist()


@torch.inference_mode()
def main():
    device = torch.device("cuda:0")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    report(phase="calibrate", step=0, of=4)
    train_slots = []
    all_stats = []
    heads = None
    for j in range(4):
        trace = read(f"train{j}_0", device)
        if heads is None:
            heads = trace["heads"]
        assert torch.equal(heads, trace["heads"])
        train_slots.append(trace["slots"])
        all_stats.append(statistics(trace))
        del trace
        report(step=j + 1)
    train = Reads(torch.cat(train_slots))
    grams = [torch.stack([item[0][i] for item in all_stats]).mean(0) for i in range(2)]
    key_metric = torch.stack([item[1] for item in all_stats]).mean(0)
    val_weight = torch.stack([item[2] for item in all_stats]).mean(0)
    freq = torch.tensor(train.counts, device=device) / train.active
    root, inverse = metric_transforms(key_metric, val_weight, freq)
    unit = torch.eye(DIM, device=device).expand(grams[0].size(0), 4, DIM, DIM)
    raw = Basis(grams, [unit, unit], [unit, unit])
    weighted = Basis(grams, root, inverse)
    mean = mean_bases(grams)
    write("settings", dict(heads=heads.tolist(), train_stages=train.counts, train_ticks=train.groups[PASSES],
                           bulk=T, exact_rows=64, tile=TILE, dtype="bf16 coefficients, means and decoders",
                           device=torch.cuda.get_device_name(device)))
    report(phase="plan", step=0, of=len(RANKS))
    plans = []
    for j, rank in enumerate(RANKS):
        independent = tuple(((i,), rank, 0) for i in PASSES)
        anchor_cost = train.groups[PASSES] * DIM * T
        mean_rank = max(0, tile_floor(rank - anchor_cost / (train.active * (T + DIM))))
        plans += [
            ("ind", rank, independent, raw, False),
            ("weighted_ind", rank, independent, weighted, False),
            ("mean", rank, mean_rank, None, False),
            ("joint", rank, select(raw, train, rank), raw, False),
            ("weighted_joint", rank, select(weighted, train, rank), weighted, False),
            ("weighted_separate", rank, select(weighted, train, rank, True), weighted, True),
        ]
        report(step=j + 1)
    report(phase="evaluate", step=0, of=4)
    for j in range(4):
        trace = read(f"validation{j}_0", device)
        assert torch.equal(heads, trace["heads"])
        reads = Reads(trace["slots"])
        dense = probabilities(trace["q"], trace["k"]) @ trace["v"]
        reference = trace["y"]
        denominator = reference.square().sum((-1, -2)).cpu().tolist()
        write("reference", dict(j=j, start=trace["start"], stages=reads.counts, ticks=reads.groups[PASSES],
                                full_bytes_per_head=reads.full, denominator=denominator,
                                dense_error=(dense - reference).square().sum((-1, -2)).cpu().tolist()))
        for mode, rank, config, basis, separate in plans:
            is_mean = mode == "mean"
            key = mean_codec(trace["k"], mean[0], config) if is_mean else basis.encode_decode(trace["k"], 0, config)
            value = mean_codec(trace["v"], mean[1], config) if is_mean else basis.encode_decode(trace["v"], 1, config)
            error = evaluate(trace, key, value, reference)
            fields = dict(j=j, mode=mode, rank=rank, config=config, error=error,
                          train_bytes_per_head=train.cost(config, separate, is_mean),
                          bytes_per_head=reads.cost(config, separate, is_mean),
                          separate_bytes_per_head=None if is_mean else reads.cost(config, True))
            if mode == "weighted_joint":
                fields["key_only"] = evaluate(trace, key, trace["v"], reference)
                fields["value_only"] = evaluate(trace, trace["k"], value, reference)
            write("screen", fields)
        del trace, key, value, dense, reference
        report(step=j + 1)


if __name__ == "__main__":
    main()
