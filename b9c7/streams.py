import os
import json
import zlib
from pathlib import Path
import numpy as np
import torch

out=Path(os.environ['OUT'])
width=1024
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



def roundtrip(words):
    # Shuffle byte significance before lossless compression.
    shuffled=words.astype('<u2',copy=False).view(np.uint8).reshape(-1,2).T.tobytes()
    enc=zlib.compressobj(1,zlib.DEFLATED,-15)
    stream=enc.compress(shuffled)+enc.flush()
    rec=np.frombuffer(zlib.decompress(stream,-15),np.uint8).reshape(2,-1).T.copy()
    return sectors(len(stream)),rec.view('<u2').ravel()


def order(x):
    return x ^ np.where(x & 32768,65535,32768).astype(np.uint16)


def inverse(x):
    return x ^ np.where(x & 32768,32768,65535).astype(np.uint16)


def sizes(words):
    private=np.zeros((4,words.shape[1]),np.int64)
    dep=np.zeros_like(private)
    for t in range(words.shape[1]):
        anchor=order(words[0,t]).astype(np.int32)
        for j in range(4):
            w=words[j,t]
            size,restored=roundtrip(w)
            assert np.array_equal(w,restored)
            private[j,t]=min(size,2*width)
            if j:
                delta=((order(w).astype(np.int32)-anchor+32768)%65536)-32768
                zz=np.where(delta<0,-2*delta-1,2*delta).astype(np.uint16)
                size,z=roundtrip(zz)
                zi=z.astype(np.int32)
                signed=np.where(zi%2,-((zi+1)//2),zi//2)
                assert np.array_equal(w,inverse(((anchor+signed)%65536).astype(np.uint16)))
                dep[j,t]=size
    return private,dep


def costs(private,dep,live):
    result=[]
    for mask in range(8):
        child=[j for j in range(1,4) if (mask>>(j-1))&1]
        root_events=live[:,[0]+child].any(1).sum()
        total=private[0]*(1+root_events)
        for j in range(1,4):
            total=total+(dep[j] if j in child else private[j])*(1+live[:,j].sum())
        result.append(total)
    return np.array(result)


root=out.parent/'traces'
paths=[p for split in ('train','validation') for p in sorted(root.glob(split+'*.pt'))]
assert len(paths)==16
def load(path): return torch.load(path,weights_only=True,mmap=True,map_location='cpu')
cal=[(load(p)['slots'].numpy()>=0) for p in paths[:4]]
with (out/'results.jsonl').open('x') as f:
    for s,path in enumerate(paths,1):
        trace=load(path)
        n=trace['prompt'].size(1)
        slots=trace['slots'].numpy()
        live=slots>=0
        tail=256*int(np.maximum(slots+1,0).sum())
        totals=dict(raw=0,private=0,conditional=0,exponent=0,residual_bytes=0,dependent_words=0,
                    checked_words=0)
        for axis in ('k','v'):
            for h in (0,16,32,46):
                data=trace[axis][h,:,:n].contiguous()
                assert data.dtype==torch.bfloat16
                words=data.view(torch.int16).numpy().view(np.uint16).reshape(4,-1,width)
                priv,dep=sizes(words)
                exp=independent(words)
                choose=sum(costs(priv,dep,l) for l in cal).argmin(0)
                tc=costs(priv,dep,live)
                fixed=words.nbytes+32*words.shape[1]*(1+live.any(1).sum())+tail
                totals['raw']+=int(live.sum())*n*256+tail
                totals['private']+=int(fixed+tc[0].sum())
                totals['conditional']+=int(fixed+tc[choose,np.arange(len(choose))].sum())
                totals['exponent']+=int(fixed+((1+live.sum(0))[:,None]*exp).sum())
                totals['residual_bytes']+=int(dep[1:].sum())
                totals['dependent_words']+=words[1:].size
                totals['checked_words']+=words.size
        row=dict(trace=path.stem,**totals)
        print(json.dumps(row),file=f,flush=True)
        print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=16)))
