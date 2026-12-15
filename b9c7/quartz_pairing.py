"""CPU matched-read sham comparison for cross-pass factor covariance."""
import torch

from quartz_screen import (
    BASE, BULK, DIM, N, T, Basis, Reads, block_diagonal, centered, evaluate,
    metric_transforms, private_blocks, report, stacked, statistics, write,
)

HEAD_ROWS = [0, 1, 6, 7, 14, 15, 22, 23, 30, 31, 46, 47]
LATE = (1, 2, 3)
SHIFTS = (0, 0, 29, 58)


def read_subset(split_name, j):
    data = torch.load(BASE / "traces" / f"{split_name}{j}_0.pt", mmap=True, weights_only=True)
    assert data["prompt"].shape == (1, N)
    return {name: data[name][HEAD_ROWS].float() for name in ("q", "k", "v", "y")} | {
        "slots": data["slots"], "heads": data["heads"].flatten()[HEAD_ROWS], "start": data["start"],
    }


def shifted_gram(rows):
    x, _ = centered(rows)
    shifted = torch.stack([x[:, i].roll(s, dims=-2) for i, s in enumerate(SHIFTS)], dim=1)
    joined = stacked(shifted)
    return joined.mT @ joined / T


def price(reads, rank):
    a0 = reads.counts[0]
    means = (reads.active - a0) * DIM
    exact = (a0 * T + reads.side) * DIM
    return 4 * (means + exact + reads.group(LATE, rank, 0))


@torch.inference_mode()
def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    report(phase="calibrate", step=0, of=4)
    native_stats, shifted, train_slots = [], [], []
    head_ids = None
    for j in range(4):
        t = read_subset("train", j)
        if head_ids is None:
            head_ids = t["heads"]
        assert torch.equal(t["heads"], head_ids)
        native_stats.append(statistics(t))
        shifted.append([shifted_gram(t[axis]) for axis in ("k", "v")])
        train_slots.append(t["slots"])
        report(step=j + 1)
    train = Reads(torch.cat(train_slots))
    grams = [torch.stack([item[0][i] for item in native_stats]).mean(0) for i in range(2)]
    shifts = [torch.stack([item[i] for item in shifted]).mean(0) for i in range(2)]
    blocks = [block_diagonal(private_blocks(gram)) for gram in grams]
    for gram, shifted_ in zip(grams, shifts):
        assert torch.allclose(private_blocks(gram), private_blocks(shifted_), rtol=2e-5, atol=1e-6)
    key_metric = torch.stack([item[1] for item in native_stats]).mean(0)
    val_metric = torch.stack([item[2] for item in native_stats]).mean(0)
    frequency = torch.tensor(train.counts) / train.active
    root, inverse = metric_transforms(key_metric, val_metric, frequency)
    models = {n: Basis(g, root, inverse) for n, g in (
        ("paired", grams), ("shifted", shifts), ("blocked", blocks),
    )}
    write("settings", dict(head_rows=HEAD_ROWS, head_ids=head_ids.tolist(), shifts=SHIFTS,
                           train_stages=train.counts, late_train_ticks=train.groups[LATE]))
    report(phase="evaluate", step=0, of=4)
    for j in range(4):
        t = read_subset("validation", j)
        assert torch.equal(t["heads"], head_ids)
        reads = Reads(t["slots"])
        write("reference", dict(j=j, full=reads.full, denominator=t["y"].square().sum((-1,-2)).tolist()))
        for mode, basis in models.items():
            for rank in (168, 192):
                config = ((LATE, rank, 0),)
                key = basis.encode_decode(t["k"], 0, config)
                value = basis.encode_decode(t["v"], 1, config)
                assert torch.equal(key[:, 0], t["k"][:, 0]) and torch.equal(value[:, 0], t["v"][:, 0])
                error = evaluate(t, key, value, t["y"])
                write("screen", dict(j=j, mode=mode, rank=rank, price=price(reads, rank), error=error))
        report(step=j + 1)


if __name__ == "__main__":
    main()
