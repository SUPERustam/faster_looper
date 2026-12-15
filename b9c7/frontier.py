import os
import itertools
import json
from pathlib import Path
import numpy as np
import torch

width=1024
out=Path(os.environ['OUT'])
def sectors(n):
    return ((n + 31)//32)*32


def independent(words):
    e = ((words >> 7) & 255).astype(np.int32)
    center = np.rint(e.mean(-1, keepdims=True)).astype(np.int32)
    sizes = [np.full(center.shape[:-1], width)]
    for b in (2,3,4):
        index = e - center + (1 << (b-1))-1
        escaped = (index < 0) | (index >= (1 << b)-1)
        sizes.append(sectors(b*width//8 + escaped.sum(-1)))
    return width + np.minimum.reduce(sizes)


forests=[f for f in itertools.product(range(4),repeat=4) if all(f[f[j]]==f[j] for j in range(4))]
identity=forests.index((0,1,2,3))
budgets=np.arange(17)


def price(trace):
    n=trace['prompt'].size(1)
    tiles=n*128//width
    slots=trace['slots'].numpy()
    live=slots>=0
    reads=np.zeros(4,np.int64)
    for axis in ('k','v'):
        for h in (0,16,32,46):
            a=trace[axis][h,:,:n].contiguous()
            assert a.dtype==torch.bfloat16
            w=a.view(torch.int16).numpy().view(np.uint16).reshape(4,-1,width)
            reads+=independent(w).sum(1)
    # Eight sampled head/axis combinations and one shared header per tile.
    headers=8*32*tiles
    raw_setup=8*4*n*256
    tail=int(np.maximum(slots+1,0).sum())*8*256
    raw_decode=int(live.sum())*n*8*256+tail
    fixed=raw_setup+headers*(1+int(live.any(1).sum()))+tail
    residual=8*n*128*budgets//8
    costs=np.full((17,len(forests)),fixed,dtype=np.int64)
    for col,f in enumerate(forests):
        for j,parent in enumerate(f):
            if parent==j:
                users=[k for k in range(4) if f[k]==j]
                costs[:,col]+=reads[j]*(1+int(live[:,users].any(1).sum()))
            else:
                costs[:,col]+=residual*(1+int(live[:,j].sum()))
    assert np.all(costs[:,identity]==costs[0,identity])
    return costs,raw_decode


root=out.parent/'traces'
training=np.zeros((17,len(forests)),dtype=np.int64)
paths=[p for split in ('train','validation') for p in sorted(root.glob(split+'*.pt'))]
assert len(paths)==16
with (out/'results.jsonl').open('x') as dest:
    for step,p in enumerate(paths,1):
        trace=torch.load(p,mmap=True,weights_only=True,map_location='cpu')
        costs,raw=price(trace)
        if p.stem.startswith('train'):
            training+=costs
            chosen=training.argmin(1)
        else:
            assert step>4
        selected=costs[budgets,chosen]
        assert np.all(costs.min(1)<=selected)
        row=dict(trace=p.stem,raw=raw,independent=int(costs[0,identity]),selected=selected.tolist(),
                 oracle=costs.min(1).tolist(),layouts=[forests[j] for j in chosen])
        print(json.dumps(row),file=dest,flush=True)
        print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=step,of=16)))
