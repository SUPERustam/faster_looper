import os
import math
import json
from pathlib import Path
import torch

out=Path(os.environ['OUT'])
torch.backends.cuda.matmul.allow_tf32=False


def split_count(length):
    blocks=math.ceil(length/128)
    sms=torch.cuda.get_device_properties(0).multi_processor_count*2
    eff={}
    for i in range(1,min(128,blocks,sms)+1):
        if i>1 and math.ceil(blocks/i)==math.ceil(blocks/(i-1)):
            continue
        waves=16*i/sms
        eff[i]=waves/math.ceil(waves)
    return next(i for i,e in eff.items() if e>=0.85*max(eff.values()))


def online(score,v,splits,reverse,cast):
    blocks=math.ceil(score.shape[-1]/128)
    per=math.ceil(blocks/splits)
    parts=[]
    for start in range(0,blocks,per):
        order=list(range(start,min(blocks,start+per)))
        if reverse:
            order.reverse()
        peak=torch.full_like(score[:,:,0],-torch.inf)
        denom=torch.zeros_like(peak)
        accum=torch.zeros_like(score[:,:,:128])
        for b in order:
            sl=slice(128*b,128*(b+1))
            s=score[:,:,sl]
            new=torch.maximum(peak,s.amax(-1))
            scale=(peak-new).exp()
            prob=(s-new[:,:,None]).exp()
            denom=denom*scale+prob.sum(-1)
            p=prob.bfloat16().float() if cast else prob
            accum=accum*scale[:,:,None]+p@v[:,sl]
            peak=new
        parts.append((peak+denom.log(),accum/denom[:,:,None]))
    lse=torch.stack([p[0] for p in parts])
    coeff=lse.softmax(0)
    return (coeff[:,:,:,None]*torch.stack([p[1] for p in parts])).sum(0)


def residuals(trace,h):
    n=trace['prompt'].size(1)
    q,k,v=[trace[a][h].cuda().float() for a in ('q','k','v')]
    scores=q@k.transpose(1,2)/math.sqrt(128)
    scores.masked_fill_(torch.arange(n+31,device='cuda')[None,:]>
                        n+torch.arange(31,device='cuda')[:,None],-torch.inf)
    pre=online(scores,v,split_count(n+1),True,True).contiguous()
    assert pre.dtype==torch.float32 and torch.isfinite(pre).all()
    # Absolute values retain the float bin and distance to its BF16 midpoint.
    low=pre.abs().view(torch.int32).bitwise_and(65535)
    near=(low-32768).abs().amin(-1)
    bad=(pre.bfloat16().view(torch.int16)!=trace['y'][h].cuda().view(torch.int16)).sum(-1)
    return near.cpu(),bad.cpu()


assert torch.cuda.device_count()==1
threshold=-1
rng=torch.Generator().manual_seed(938249)
with (out/'results.jsonl').open('x') as f:
    for s,path in enumerate([p for split in ('train','validation')
                             for p in sorted((out.parent/'traces').glob(split+'*.pt'))],1):
        trace=torch.load(path,mmap=True,weights_only=True)
        pairs=[residuals(trace,h) for h in (0,16,32,46)]
        near,bad=[torch.stack(z) for z in zip(*pairs)]
        if path.stem.startswith('train') and (bad>0).any():
            threshold=max(threshold,int(near[bad>0].max()))
        selected=near<=threshold
        count=int(selected.sum())
        perm=torch.randperm(selected.numel(),generator=rng)[:count]
        rand=bad.flatten().clone()
        rand[perm]=0
        row=dict(trace=path.stem,threshold=threshold,head_queries=selected.numel(),
                 selected=count,head_groups=selected[0].numel(),selected_groups=int(selected.any(0).sum()),
                 oracle_heads=int((bad>0).sum()),oracle_groups=int((bad>0).any(0).sum()),
                 errors=int(bad.sum()),missed=int(bad[~selected].sum()),random_missed=int(rand.sum()))
        print(json.dumps(row),file=f,flush=True)
        print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=16)))
