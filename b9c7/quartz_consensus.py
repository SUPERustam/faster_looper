"""Lossless consensus exponent panels with explicit co-read and setup prices."""
from collections import Counter
import json
import os
from pathlib import Path
import struct

import numpy as np
import torch

BASE = Path(os.environ["BASE"])
OUT = Path(os.environ["OUT"])
PASSES = (0, 1, 2, 3)
GROUPS = (PASSES, PASSES[1:])
HEADS = (0, 14, 30, 46)
TILE = 32
SECTOR = 32
HEADER = 32
FORMAT = "<BBBBHH"


def pack_bits(values, width):
    shifts = np.arange(width, dtype=np.uint8)
    bits = ((values[:, None] >> shifts) & 1).astype(np.uint8, copy=False)
    return np.packbits(bits.ravel(), bitorder="little").tobytes()


def unpack_bits(payload, count, width):
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little", count=count * width)
    shifts = np.arange(width, dtype=np.uint8)
    return (bits.reshape(count, width) << shifts).sum(axis=1, dtype=np.uint8)


def exponent_stream(exponents, prefix=b"", group=0, kind=0):
    histogram = np.bincount(exponents, minlength=256)
    order = np.argsort(-histogram, kind="stable")
    common = np.cumsum(histogram[order], dtype=np.int64)
    count = len(exponents)
    width = min((2, 3, 4, 8), key=lambda w: (
        (count * w + 7) // 8 + (count - common[(1 << w) - 2] if w < 8 else 0), w))
    if width == 8:
        palette = b""
        packed = exponents.tobytes()
        literals = b""
    else:
        escape = (1 << width) - 1
        items = order[:escape][histogram[order[:escape]] != 0].astype(np.uint8)
        lut = np.full(256, escape, dtype=np.uint8)
        lut[items] = np.arange(len(items), dtype=np.uint8)
        codes = lut[exponents]
        palette = items.tobytes()
        packed = pack_bits(codes, width)
        literals = exponents[codes == escape].tobytes()
    header = struct.pack(FORMAT, width, len(palette), group, kind, count, len(prefix)) + palette
    stream = header.ljust(HEADER, b"\0") + prefix + packed + literals
    return stream.ljust((len(stream) + SECTOR - 1) // SECTOR * SECTOR, b"\0")


def read_exponent_stream(stream):
    width, length, group, kind, count, prefix_bytes = struct.unpack_from(FORMAT, stream)
    offset = HEADER + prefix_bytes
    prefix = stream[HEADER:offset]
    if width == 8:
        exponents = np.frombuffer(stream, dtype=np.uint8, count=count, offset=offset)
    else:
        palette = np.frombuffer(stream, dtype=np.uint8, count=length, offset=struct.calcsize(FORMAT))
        codes = unpack_bits(stream[offset:], count, width)
        escaped = codes == (1 << width) - 1
        exponents = np.empty(count, dtype=np.uint8)
        exponents[~escaped] = palette[codes[~escaped]]
        exponents[escaped] = np.frombuffer(stream, dtype=np.uint8, count=int(escaped.sum()),
                                          offset=offset + (count * width + 7) // 8)
    return exponents, prefix, group, kind


def word_fields(words):
    exponent = ((words >> 7) & 255).astype(np.uint8)
    private = ((words & 127) | ((words >> 8) & 128)).astype(np.uint8)
    return exponent, private


def vote(exponents, weights):
    vote_scores = (exponents[:, None, :] == exponents[None, :, :]) * weights[None, :, None]
    choices = vote_scores.sum(axis=1).argmax(axis=0)
    return exponents[choices, np.arange(exponents.shape[1])]


def packed_tile(words, weights):
    exponents, private = word_fields(words)
    independent = tuple(exponent_stream(exponents[i], private[i].tobytes()) for i in PASSES)
    yield (), independent, b""
    for group in GROUPS:
        common = vote(exponents[list(group)], weights[list(group)])
        mask = sum(1 << i for i in group)
        shared = exponent_stream(common, group=mask, kind=1)
        packed = list(independent)
        for i in group:
            differs = exponents[i] != common
            bitmap = np.packbits(differs, bitorder="little").tobytes()
            payload = private[i].tobytes() + bitmap
            packed[i] = exponent_stream(exponents[i, differs], payload, group=mask, kind=2)
        yield group, tuple(packed), shared


def restore(layout):
    stages, panels, shared = layout
    common = None
    mask = sum(1 << i for i in stages)
    if shared:
        common, prefix, membership, kind = read_exponent_stream(shared)
        assert not prefix and membership == mask and kind == 1
    decoded = []
    for i, panel in enumerate(panels):
        exp, prefix, membership, kind = read_exponent_stream(panel)
        if i not in stages:
            assert not kind and not membership
            raw = np.frombuffer(prefix, dtype=np.uint8)
            assert len(raw) == len(exp)
        else:
            assert kind == 2 and membership == mask
            n = len(common)
            raw = np.frombuffer(prefix, dtype=np.uint8, count=n)
            replaces = np.unpackbits(np.frombuffer(prefix[n:], dtype=np.uint8), bitorder="little", count=n).astype(bool)
            assert len(exp) == replaces.sum()
            repaired = common.copy()
            repaired[replaces] = exp
            exp = repaired
        raw = raw.astype(np.uint16)
        word = (exp.astype(np.uint16) << 7) | (raw & 127) | ((raw & 128) << 8)
        decoded.append(word)
    return np.stack(decoded)


class Occupancy:
    def __init__(self, slots):
        active = slots >= 0
        self.stage = active.sum(0).numpy()
        self.union = {group: int(active[:, group].any(-1).sum()) for group in GROUPS}
        self.generated = int((slots[active] + 1).sum())

    def cost(self, layout, separate=False):
        group, panels, shared = layout
        shared_count = 0 if not group else (sum(self.stage[i] for i in group) if separate else self.union[group])
        return sum(int(a) * len(stream) for a, stream in zip(self.stage, panels)) + int(shared_count) * len(shared)


def encoded_size(layout):
    _, panels, shared = layout
    return sum(map(len, panels)) + len(shared)


def trace_paths():
    return [(f"train{i}_0", "train") for i in range(4)] + [
        (f"validation{i}_{j}", "validation") for i in range(4) for j in range(3)
    ]


def load(label):
    return torch.load(BASE / "traces" / (label + ".pt"), mmap=True, weights_only=True)


def evaluate(label, split, train):
    trace = load(label)
    n = trace["prompt"].size(1)
    occupancy = Occupancy(trace["slots"])
    reads = Counter()
    storage = Counter()
    groups = Counter()
    words_checked = 0
    for axis in ("k", "v"):
        values = trace[axis][list(HEADS), :, :n].contiguous().view(torch.int16).numpy().view(np.uint16)
        for head in range(len(HEADS)):
            for start in range(0, n, TILE):
                words = values[head, :, start:start + TILE].reshape(4, -1)
                layouts = list(packed_tile(words, train.stage))
                independent = layouts[0]
                chosen = min(layouts, key=lambda x: train.cost(x) + 4 * encoded_size(x))
                assert np.array_equal(restore(independent), words)
                assert np.array_equal(restore(chosen), words)
                words_checked += 2 * words.size
                reads["independent"] += occupancy.cost(independent)
                reads["consensus"] += occupancy.cost(chosen)
                reads["separate"] += occupancy.cost(chosen, separate=True)
                storage["independent"] += encoded_size(independent)
                storage["consensus"] += encoded_size(chosen)
                groups[str(chosen[0])] += 1
    generated = occupancy.generated * 128 * 2 * len(HEADS) * 2
    raw_prefix = n * 128 * 2 * len(HEADS) * 2 * 4
    raw_reads = n * 128 * 2 * len(HEADS) * 2 * int(occupancy.stage.sum())
    return dict(label=label, split=split, n=n, words_checked=words_checked, groups=groups,
                raw_prefix=raw_prefix, raw_total=raw_reads + generated, generated=generated,
                decode={k: v + generated for k, v in reads.items()}, storage=storage,
                total={k: reads[k] + generated + raw_prefix + v for k, v in storage.items()})


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    slots = torch.cat([load(f"train{i}_0")["slots"] for i in range(4)])
    train = Occupancy(slots)
    paths = trace_paths()
    print('::orx:: ' + json.dumps(dict(phase="evaluate", step=0, of=len(paths))), flush=True)
    with (OUT / "screen.jsonl").open("x") as f:
        for index, (label, split) in enumerate(paths):
            row = evaluate(label, split, train)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            print(label, row["words_checked"], row["groups"], row["total"], flush=True)
            print('::orx:: ' + json.dumps(dict(step=index + 1)), flush=True)


if __name__ == "__main__":
    main()
