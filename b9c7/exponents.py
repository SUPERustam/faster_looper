import os
import json
from pathlib import Path
import numpy as np
import torch

out = Path(os.environ["OUT"])
traces = out.parent / "traces"
width = 1024


def coding(exponent, origin, bits):
    # Last code escapes to a literal exponent stream. Charge padded sectors.
    limit = (1 << bits) - 1
    diff = exponent - origin
    escape = (diff < 0) | (diff >= limit)
    code = np.where(escape, limit, diff).astype(np.uint8)
    decoded = origin + code
    decoded[code == limit] = exponent[escape]
    assert np.array_equal(decoded, exponent)
    size = bits * width // 8 + escape.sum(-1)
    return ((size + 31) // 32) * 32


def evaluate(raw, mask_counts, tail):
    exp = ((raw >> 7) & 255).astype(np.int16)
    sign_frac = raw & np.uint16(0x807f)
    assert np.array_equal(raw, sign_frac | (exp.astype(np.uint16) << 7))
    exp = exp.reshape(4, -1, width)
    center = np.rint(exp.mean(-1, keepdims=True)).astype(np.int16)
    # Choose lowest stored length per independent tile, including the raw option.
    private = np.minimum.reduce([coding(exp, center - ((1 << (b-1))-1), b)
                                 for b in (2, 3, 4)] + [np.full(center.shape[:-1], width)])
    anchor = 2
    delta = coding(exp, exp[anchor] - 1, 2)
    # Select independently per tile on all-four storage. Unused anchor low
    # bytes need never be read. One shared header stores offsets and modes.
    use_delta = delta < private
    use_delta[anchor] = False
    totals = dict(raw=tail, independent=tail, recurrent=tail)
    for m, count in enumerate(mask_counts):
        if not m or not count:
            continue
        ids = [i for i in range(4) if (1 << i) & m]
        fixed = 32 + width * len(ids)
        free = fixed + private[ids].sum(0)
        dep = fixed + np.where(use_delta[ids], delta[ids], private[ids]).sum(0)
        if anchor not in ids:
            dep += private[anchor] * use_delta[ids].any(0)
        totals['raw'] += int(count * len(free) * len(ids) * 2 * width)
        totals['independent'] += int(count * free.sum())
        totals['recurrent'] += int(count * dep.sum())
    return totals


paths = [p for split in ('train','validation') for p in sorted(traces.glob(split+'*.pt'))]
assert len(paths) == 16
with (out/'results.jsonl').open('x') as f:
    for s,path in enumerate(paths,1):
        trace = torch.load(path, mmap=True, weights_only=True, map_location='cpu')
        live = trace['slots'] >= 0
        counts = torch.bincount((live * torch.tensor([1,2,4,8])).sum(1), minlength=16).tolist()
        tail = 256 * int((trace['slots'][live] + 1).sum())
        n = trace['prompt'].shape[1]
        totals = dict(raw=0, independent=0, recurrent=0)
        for axis in ('k','v'):
            for h, data in enumerate(trace[axis]):
                assert data.dtype == torch.bfloat16
                raw = data[:,:n].contiguous().view(torch.int16).numpy().view(np.uint16)
                row = evaluate(raw, counts, tail)
                print(json.dumps(dict(trace=path.stem, axis=axis, head=h, **row)), file=f)
                for k,v in row.items():
                    totals[k] += v
        f.flush()
        print(path.stem, totals)
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=16)))
