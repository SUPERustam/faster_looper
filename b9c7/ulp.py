import os
import json
from itertools import permutations
from pathlib import Path
import numpy as np
import torch

out = Path(os.environ["OUT"])
traces = out.parent / 'traces'
width = 1024
pairs = list(permutations(range(4),2))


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


def attendance(live):
    active = live.sum(0).numpy()
    extra = np.array([int((live[:,j] & ~live[:,i]).sum()) for i,j in pairs])
    return active,extra


def order(words):
    return np.where(words & 0x8000,words ^ 0xffff,words ^ 0x8000).astype(np.int32)


def ordered_code(words):
    u = order(words)
    length = []
    for i,j in pairs:
        d = u[j]-u[i]
        z = np.where(d < 0, -2*d-1, 2*d)
        sizes = []
        for b in (4,6,8,10,12):
            escape = z >= (1 << b)-1
            sizes.append(sectors(b*width//8 + 2*escape.sum(-1)))
            # Verify the escaped-literal path and signed inverse on actual inputs.
            if b == 8:
                code = np.minimum(z,255).astype(np.uint8).astype(np.int32)
                decoded = u[i]+np.where(code%2, -(code+1)//2, code//2)
                raw = np.where(decoded & 0x8000,decoded ^ 0x8000,decoded ^ 0xffff).astype(np.uint16)
                raw[code == 255] = words[j][escape]
                assert np.array_equal(raw,words[j])
        length.append(np.minimum.reduce(sizes))
    return np.array(length)


def differences(private, residual, occupancy):
    active,extra = occupancy
    return np.stack([active[j]*(residual[p]-private[j])+extra[p]*private[i]
                     for p,(i,j) in enumerate(pairs)])


def measure(words,train,live,tail):
    priv = independent(words)
    residual = ordered_code(words)
    actual = attendance(live)
    ticks = int(live.any(-1).sum())
    fixed = 32*ticks*priv.shape[1] + tail
    base = fixed + int((priv*actual[0][:,None]).sum())
    raw = tail + int(actual[0].sum())*2*width*priv.shape[1]
    result = dict(raw=raw,independent=base)
    extra = differences(priv,residual,actual)
    for label,occ in [('priced',train),('storage',(np.ones(4,dtype=int),np.zeros(12,dtype=int)))]:
        cost = differences(priv,residual,occ)
        best = cost.argmin(0)
        tile = np.arange(len(best))
        result[label] = base + int(np.where(cost[best,tile]<0,extra[best,tile],0).sum())
    return result


paths = [p for s in ('train','validation') for p in sorted(traces.glob(s+'*.pt'))]
assert len(paths)==16
def load(path):
    return torch.load(path, mmap=True, weights_only=True,map_location='cpu')
train=attendance(torch.cat([load(p)['slots']>=0 for p in paths[:4]]))
with (out/'results.jsonl').open('x') as f:
    for s,path in enumerate(paths,1):
        trace=load(path)
        n=trace['prompt'].size(1)
        live=trace['slots']>=0
        tail=256*int((trace['slots'][live]+1).sum())
        total=dict(raw=0,independent=0,priced=0,storage=0)
        for axis in ('k','v'):
            for h in (0,16,32,46):
                x=trace[axis][h,:,:n].contiguous()
                assert x.dtype==torch.bfloat16
                words=x.view(torch.int16).numpy().view(np.uint16).reshape(4,-1,width)
                r=measure(words,train,live,tail)
                print(json.dumps(dict(trace=path.stem,axis=axis,head=h,**r)),file=f)
                for k,v in r.items():
                    total[k]+=v
        f.flush()
        print(path.stem,total)
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=16)))
