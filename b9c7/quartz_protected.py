"""Price an exact first pass and train-select K/V ranks for the three late passes."""
import torch

from quartz_screen import (
    Basis, DIM, PASSES, Reads, T, evaluate, metric_transforms, probabilities,
    read, report, statistics, tile_floor, write,
)

LATE = PASSES[1:]
BUDGETS = (0.72, 0.76, 0.80, 0.85, 0.89, 0.93, 0.97)
VALUE_SHARES = (0.40, 0.50, 0.60, 0.67)
FAMILIES = {
    "weighted_balanced": ("weighted", (0.50,), (0,), False),
    "weighted_kv": ("weighted", VALUE_SHARES, (0,), False),
    "weighted_private": ("weighted", VALUE_SHARES, (8, 16), False),
    "raw_kv": ("raw", VALUE_SHARES, (0,), False),
    "weighted_independent": ("weighted", VALUE_SHARES, (0,), True),
}


class ProtectedReads(Reads):
    @property
    def exact_bytes(self):
        return 4 * (self.counts[0] * T + self.side) * DIM

    @property
    def fixed_bytes(self):
        means = 4 * sum(self.counts[i] for i in LATE) * DIM
        return self.exact_bytes + means

    def protected_cost(self, config, separate=False):
        return self.fixed_bytes + 2 * sum(
            self.group(group, shared, private, separate)
            for axis in config for group, shared, private in axis
        )

    def axes(self, ratio, value_share, private, independent):
        remaining = self.full * ratio - self.fixed_bytes
        config = []
        for share in (1 - value_share, value_share):
            budget = remaining * share / 2
            if independent:
                unit = sum(self.group((i,), 1, 0) for i in LATE)
                rank = min(DIM, max(0, tile_floor(budget / unit)))
                config.append(tuple(((i,), rank, 0) for i in LATE))
            else:
                cost = self.group(LATE, 0, private)
                unit = self.group(LATE, 1, 0)
                rank = min(len(LATE) * DIM, max(0, tile_floor((budget - cost) / unit)))
                config.append(((LATE, rank, private),))
        result = tuple(config)
        if self.protected_cost(result) > self.full * ratio:
            raise ValueError(f"Budget {ratio} insufficient for {result}")
        return result


def selection_errors(trace, bases, candidates):
    energies = {}
    for family, config in candidates:
        basis = bases[family]
        key = basis.encode_decode(trace["k"], 0, config[0])
        value = basis.encode_decode(trace["v"], 1, config[1])
        # Only the three changing passes enter the train ranking.
        q = trace["q"][:, 1:]
        actual = probabilities(q, key[:, 1:]) @ value[:, 1:]
        energies[family, config] = (actual - trace["y"][:, 1:]).square().sum()
    return energies


@torch.inference_mode()
def main():
    device = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1
    torch.set_float32_matmul_precision("highest")
    report(phase="calibrate", step=0, of=4)
    training = []
    stats = []
    for j in range(4):
        trace = read(f"train{j}_0", device)
        if training:
            assert torch.equal(training[0]["heads"], trace["heads"])
        training.append(trace)
        stats.append(statistics(trace))
        report(step=j + 1)
    train = ProtectedReads(torch.cat([trace["slots"] for trace in training]))
    heads = training[0]["heads"]
    grams = [torch.stack([item[0][i] for item in stats]).mean(0) for i in range(2)]
    key_metric = torch.stack([item[1] for item in stats]).mean(0)
    value_metric = torch.stack([item[2] for item in stats]).mean(0)
    freq = torch.tensor(train.counts, device=device) / train.active
    root, inverse = metric_transforms(key_metric, value_metric, freq)
    unit = torch.eye(DIM, device=device).expand(grams[0].size(0), 4, DIM, DIM)
    bases = {"raw": Basis(grams, [unit, unit], [unit, unit]),
             "weighted": Basis(grams, root, inverse)}
    write("settings", dict(heads=heads.tolist(), train_stages=train.counts,
                           late_train_ticks=train.groups[LATE], train_exact_bytes_per_head=train.exact_bytes,
                           device=torch.cuda.get_device_name(device), budgets=BUDGETS))
    report(phase="plan", step=0, of=len(BUDGETS))
    selections = {}
    memo = {}
    for j, budget in enumerate(BUDGETS):
        options = {
            label: [(family, train.axes(budget, share, p, independent))
                    for share in shares for p in privates]
            for label, (family, shares, privates, independent) in FAMILIES.items()
        }
        missing = sorted({option for opts in options.values() for option in opts} - memo.keys())
        if missing:
            energies = [selection_errors(trace, bases, missing) for trace in training]
            memo.update({k: float(sum(e[k] for e in energies)) for k in missing})
        for label, choices in options.items():
            family, config = min(choices, key=lambda x: (memo[x], train.protected_cost(x[1]), x))
            selections[label, j] = family, config, memo[family, config]
        report(step=j + 1)
    del training, trace
    report(phase="evaluate", step=0, of=4)
    for j in range(4):
        trace = read(f"validation{j}_0", device)
        assert torch.equal(heads, trace["heads"])
        reads = ProtectedReads(trace["slots"])
        dense = probabilities(trace["q"], trace["k"]) @ trace["v"]
        reference = trace["y"]
        write("reference", dict(j=j, start=trace["start"], stages=reads.counts,
                                ticks=reads.groups[PASSES], late_ticks=reads.groups[LATE],
                                exact_bytes_per_head=reads.exact_bytes,
                                full_bytes_per_head=reads.full,
                                denominator=reference.square().sum((-1, -2)).cpu().tolist(),
                                dense_error=(dense - reference).square().sum((-1, -2)).cpu().tolist()))
        for (label, i), (family, config, train_sse) in selections.items():
            basis = bases[family]
            key = basis.encode_decode(trace["k"], 0, config[0])
            value = basis.encode_decode(trace["v"], 1, config[1])
            assert torch.equal(key[:, 0], trace["k"][:, 0])
            assert torch.equal(value[:, 0], trace["v"][:, 0])
            error = evaluate(trace, key, value, reference)
            fields = dict(j=j, mode=label, rank=i, nominal_budget=BUDGETS[i], config=config,
                          error=error, train_sse=train_sse,
                          train_bytes_per_head=train.protected_cost(config),
                          bytes_per_head=reads.protected_cost(config),
                          separate_bytes_per_head=reads.protected_cost(config, True))
            write("screen", fields)
        report(step=j + 1)


if __name__ == "__main__":
    main()
