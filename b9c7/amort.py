import os
import json
from pathlib import Path
import numpy as np
import torch

out = Path(os.environ["OUT"])
traces = out.parent/'traces'
width = 1024


def costs(words):
    # Per-tile pass streams from the sector-aligned physical QK layout.
    hi = words >> 8
    misses = (hi != hi[2]).sum(-1)
    streams = ((width + width//8 + misses + 31)//32)*32
    streams[2] = width
    packed = width + streams.sum(0)
    fallback = packed >= 8*width
    exp = ((words >> 7) & 255).astype(np.int16)
    origin = np.rint(exp.mean(-1, keepdims=True)).astype(np.int16)
    exps = np.full(words.shape[:-1],width)
    for bits in (2,3,4):
        code = exp-origin + ((1 << (bits-1))-1)
        esc = ((code<0) | (code >= (1<<bits)-1)).sum(-1)
        exps = np.minimum(exps, ((width*bits//8 + esc + 31)//32)*32)
    lookup = np.zeros((3,16),np.int64)
    for mask in range(1,16):
        ids = [i for i in range(4) if (1<<i)&mask]
        raw = 2*width*len(ids)
        lookup[0,mask] = raw * len(packed)
        lookup[1,mask] = (32+np.where(fallback,raw,width+streams[ids].sum(0))).sum()
        lookup[2,mask] = (32+(width+exps[ids]).sum(0)).sum()
    assert lookup[1,15]==(32+np.minimum(packed,8*width)).sum()
    return lookup


def metrics(spend,raw,ticks):
    net = spend - raw
    # Earliest tick from which cumulative savings never become negative again.
    sustained = np.maximum.accumulate(net[::-1])[::-1] <= 0
    idx = np.flatnonzero(sustained)
    return dict(total=int(spend[-1]),net_bytes=int(net[-1]),
                sustained_token=int(ticks[idx[0]]) if len(idx) else None)


paths=[p for split in ('train','validation') for p in sorted(traces.glob(split+'*.pt'))]
assert len(paths)==16
with (out/'results.jsonl').open('x') as f:
    for s,path in enumerate(paths,1):
        trace=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
        n=trace['prompt'].size(1)
        slots=trace['slots'].numpy()
        masks=((slots>=0)*np.array([1,2,4,8])).sum(1)
        counts=1+np.cumsum(slots[:,3]>=0)
        assert counts[-1]==32
        lut=np.zeros((3,16),np.int64)
        heads=(0,16,32,46)
        for axis in ('k','v'):
            for h in heads:
                data=trace[axis][h,:,:n].contiguous()
                assert data.dtype==torch.bfloat16
                words=data.view(torch.int16).numpy().view(np.uint16).reshape(4,-1,width)
                lut+=costs(words)
        tail=256*np.maximum(slots+1,0).sum(1)*len(heads)*2
        decode=np.cumsum(lut[:,masks]+tail,axis=1)
        raw=decode[0]
        record=dict(trace=path.stem,raw=int(raw[-1]),ticks=len(masks))
        for i,k in ((1,'shared'),(2,'independent')):
            # Common native prefill cancels. Retain generated tail at BF16.
            setup=int(lut[0,15]+lut[i,15])
            record[k]=dict(setup=setup,decode=int(decode[i,-1]),
                           **metrics(setup+decode[i],raw,counts))
        print(json.dumps(record),file=f,flush=True)
        print(json.dumps(record))
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=16)))
