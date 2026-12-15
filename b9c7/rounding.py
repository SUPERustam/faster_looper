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
    return (coeff[:,:,:,None]*torch.stack([p[1] for p in parts])).sum(0).bfloat16()


def audit(trace,h,n):
    q,k,v=[trace[a][h].cuda().float() for a in ('q','k','v')]
    y=trace['y'][h].cuda()
    scores=q@k.transpose(1,2)/math.sqrt(128)
    pos=torch.arange(n+31,device='cuda')[None,:]
    scores.masked_fill_(pos>n+torch.arange(31,device='cuda')[:,None],-torch.inf)
    splits=split_count(n+1)
    assert splits==split_count(n+31)
    native=[('forward_bf',splits,False,True),('reverse_bf',splits,True,True),
            ('reverse_fp',splits,True,False),('one_reverse_bf',1,True,True)]
    result={}
    def compare(value):
        return dict(bad=int((value.view(torch.int16)!=y.view(torch.int16)).sum()),
                    max_abs=float((value.float()-y.float()).abs().max()))
    for label,s,rev,cast in native:
        result[label]=compare(online(scores,v,s,rev,cast))
    prob=scores.softmax(-1)
    result['normalized_bf']=compare((prob.bfloat16().float()@v).bfloat16())
    result['normalized_fp']=compare((prob@v).bfloat16())
    return dict(compared=y.numel(),splits=splits,**result)


assert torch.cuda.device_count()==1
with (out/'results.jsonl').open('x') as f:
    for s,label in enumerate(('train0_0','validation0_0','validation0_1'),1):
        t=torch.load(out.parent/'traces'/(label+'.pt'),mmap=True,weights_only=True)
        for h in (0,16,32,46):
            row=dict(trace=label,head=h,**audit(t,h,t['prompt'].size(1)))
            print(json.dumps(row),file=f,flush=True)
            print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=3)))
