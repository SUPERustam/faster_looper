from pathlib import Path
import os,json
import numpy as np
import torch

out=Path(os.environ['OUT'])
root=out.parent/'traces'


def load(p):
    return torch.load(p,mmap=True,weights_only=True,map_location='cpu')


def order(x):
    return x ^ np.where(x & 32768,65535,32768).astype(np.int32)


def symbols(target,anchor):
    if anchor is None:
        context=np.zeros_like(target)
        word=target
    else:
        context=anchor>>8
        delta=((order(target)-order(anchor)+32768)%65536)-32768
        word=np.where(delta<0,-2*delta-1,2*delta)
    upper=word>>8
    return (context*256+upper).ravel(),word.ravel()


def counts(target,anchor):
    return np.stack([np.bincount(s,minlength=65536).reshape(256,256)
                     for s in symbols(target,anchor)])


def stream(trace,axis,h):
    n=trace['prompt'].size(1)
    tensor=trace[axis][h,:,:n].contiguous()
    assert tensor.dtype==torch.bfloat16
    return tensor.view(torch.int16).numpy().view(np.uint16).astype(np.int32)


train=[load(p) for p in sorted(root.glob('train*.pt'))]
val=[(p.stem,load(p)) for p in sorted(root.glob('validation*.pt'))]
assert len(train)==4 and len(val)==12
with (out/'results.jsonl').open('x') as f:
    step=0
    for axis in ('k','v'):
        for h in (0,16,32,46):
            for j in (1,2,3):
                hist=np.zeros((2,2,256,256),dtype=np.int64)
                for trace in train:
                    x=stream(trace,axis,h)
                    hist[0]+=counts(x[j],None)
                    hist[1]+=counts(x[j],x[0])
                smooth=hist+.5
                cost=-np.log2(smooth/smooth.sum(-1,keepdims=True))
                for label,trace in val:
                    x=stream(trace,axis,h)
                    scores={}
                    for key,table,anchor in [('independent',0,None),('aligned',1,x[0]),
                                              ('shifted',1,np.roll(x[0],29,axis=0))]:
                        scores[key]=float((counts(x[j],anchor)*cost[table]).sum())
                    row=dict(trace=label,axis=axis,head=h,stage=j+1,words=x[j].size,**scores)
                    print(json.dumps(row),file=f)
                f.flush()
                step+=1
                print('::orx:: '+json.dumps(dict(phase='audit',step=step,of=24)))
