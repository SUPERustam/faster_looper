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


from itertools import product

width = 1024

def ancestors(layout, node):
    reached = {node}
    while layout[node] != node:
        node = layout[node]
        if node in reached:
            return set()
        reached.add(node)
    return reached

layouts = [p for p in product(range(4), repeat=4) if all(ancestors(p, j) for j in range(4))]
assert len(layouts) == 125
identity = layouts.index((0, 1, 2, 3))
star = layouts.index((0, 0, 0, 0))
train = [(p.stem, load(p)) for p in sorted(root.glob('train*.pt'))]
valid = [(p.stem, load(p)) for p in sorted(root.glob('validation*.pt'))]
assert (len(train), len(valid)) == (4, 12)

def measure(trace, axis, head, cost):
    x = stream(trace, axis, head)
    n = x.shape[1]
    live = trace['slots'].numpy() >= 0
    lengths = np.zeros((4,4))
    pal = independent(x.reshape(4,-1,width)).sum(axis=1)
    for j in range(4):
        for parent in range(4):
            anchor = None if j == parent else x[parent]
            lengths[j,parent] = (counts(x[j], anchor) * cost[j,parent]).sum() / 8
    tail = int(np.maximum(trace['slots'].numpy()+1,0).sum()) * 256
    fixed = x.size*2 + tail + 32*(n*128//width)*(1+live.any(axis=1).sum())
    raw = int(live.sum())*n*256 + tail
    prices = []
    for layout in layouts:
        total = fixed
        for j,parent in enumerate(layout):
            users = [k for k in range(4) if j in ancestors(layout,k)]
            total += lengths[j,parent]*(1+live[:,users].any(axis=1).sum())
        prices.append(total)
    palette = fixed + (pal*(1+live.sum(axis=0))).sum()
    return np.array(prices),int(raw),int(palette)

with (out/'results.jsonl').open('x') as dest:
    for step,(axis,head) in enumerate(product(('k','v'),(0,16,32,46)),1):
        examples = [stream(t,axis,head) for _,t in train]
        cost = {}
        for j,parent in product(range(4),repeat=2):
            hist = sum(counts(x[j],None if j==parent else x[parent]) for x in examples)
            smooth = hist + .5
            cost[j,parent] = -np.log2(smooth/smooth.sum(-1,keepdims=True))
        training = sum(measure(t,axis,head,cost)[0] for _,t in train)
        chosen = int(training.argmin())
        for label,t in valid:
            prices,raw,palette = measure(t,axis,head,cost)
            row = dict(trace=label,axis=axis,head=head,layout=layouts[chosen],raw=raw,
                       selected=prices[chosen], independent=prices[identity], first_pass=prices[star],
                       palette=palette, oracle=float(prices.min()))
            print(json.dumps(row),file=dest,flush=True)
            print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=step,of=8)))
