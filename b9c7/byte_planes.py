import json
import os
from pathlib import Path

import torch

base = Path(os.environ["BASE"])
out = Path(os.environ["OUT"])
anchor = 2
width = 1024  # Eight complete 128-coordinate token rows.
shifts = torch.arange(8, device="cuda", dtype=torch.int32)


def residual_stream(upper, prediction, lower, original):
    mismatch = upper != prediction
    groups = mismatch.reshape(*mismatch.shape[:-1], -1, 8)
    bitmap = (groups.int() << shifts).sum(-1).byte()
    decoded_mask = ((bitmap.int().unsqueeze(-1) >> shifts) & 1).bool().reshape_as(mismatch)
    literals = upper[mismatch]
    recovered = prediction.clone().masked_scatter_(decoded_mask, literals)
    assert torch.equal((recovered.short() << 8) | lower.short(), original)
    return mismatch.sum(-1)


def traffic(raw, active, pos, mode):
    # Input shape is heads x four passes x tiles x words.
    upper = (raw >> 8).byte()
    lower = raw.byte()
    if mode == "adjacent":
        pairs = upper.reshape(*raw.shape[:-1], 4, 2, 128)
        first, second = pairs.unbind(-2)
        odd = raw.reshape_as(pairs).select(-2, 1).contiguous().flatten(-2)
        counts = residual_stream(second.contiguous().flatten(-2), first.contiguous().flatten(-2),
                                 odd.byte(), odd)
        dependent = list(range(4))
        shared = 0
        fixed = width + width // 2 + width // 16
    else:
        pred = upper[:, anchor]
        if mode == "shift29":
            pred = pred.flatten(-2).roll(29 * 128, -1).reshape_as(pred)
        dependent = [0, 1, 3]
        counts = torch.stack([residual_stream(upper[:, i], pred, lower[:, i], raw[:, i])
                              for i in dependent], dim=1)
        shared = width
        fixed = width + width // 8
    # Each stream starts on a 32-byte sector; one 32-byte tile header
    # contains offsets and a raw-mode flag. Model cold sector demand.
    sizes = ((counts + fixed + 31) // 32) * 32
    encoded = shared + sizes.sum(1)
    if mode != "adjacent":
        encoded += width  # anchor low plane
    use_raw = encoded >= 8 * width
    total = sum(active) * 32 + torch.zeros_like(encoded)
    for mask, ticks in enumerate(active):
        if not ticks:
            continue
        selected = [i for i in range(4) if mask & (1 << i)]
        demand = shared + sum(sizes[:, j] for j, i in enumerate(dependent) if i in selected)
        if mode != "adjacent" and anchor in selected:
            demand += width
        total += ticks * torch.where(use_raw, 2 * width * len(selected), demand)
    # Native appended positions, including the current decode row.
    return total.sum(-1) + pos * 256


files = [p for split in ("train", "validation")
         for p in sorted((base / "traces").glob(split + "*.pt"))]
assert len(files) == 16 and torch.cuda.device_count() == 1
with (out / "per_head.jsonl").open("x") as dest:
    for step, path in enumerate(files, 1):
        trace = torch.load(path, mmap=True, weights_only=True)
        n = trace["prompt"].shape[1]
        slots = trace["slots"]
        live = slots >= 0
        active = torch.bincount((live * torch.tensor([1, 2, 4, 8])).sum(1), minlength=16).tolist()
        active[0] = 0
        pos = int((slots[live] + 1).sum())
        raw_bytes = (int(live.sum()) * n + pos) * 256
        for axis in ("k", "v"):
            source = trace[axis]
            assert source.dtype == torch.bfloat16
            for head in range(0, len(source), 2):
                words = source[head:head+2, :, :n].cuda().contiguous().view(torch.int16)
                words = words.reshape(2, 4, -1, width)
                modes = {mode: traffic(words, active, pos, mode).tolist()
                         for mode in ("cross", "shift29", "adjacent")}
                for h in range(2):
                    row = dict(trace=path.stem, head=head+h, axis=axis, raw=raw_bytes,
                               **{mode: vals[h] for mode, vals in modes.items()})
                    print(json.dumps(row), file=dest)
        dest.flush()
        print('::orx:: ' + json.dumps(dict(phase="audit", step=step, of=len(files))))
