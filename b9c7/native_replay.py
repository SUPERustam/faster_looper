from pathlib import Path
import os
import json
import numpy as np
import torch
from flash_attn import flash_attn_func
from cobalt_unpack import pack, scores

out=Path(os.environ['OUT'])
assert torch.cuda.device_count()==1


def decode(x,n):
    # Decode the prefix and preserve the generated tail in its native format.
    ar=x[:,:n].contiguous().view(torch.int16).numpy().view(np.uint16)
    tiles=np.ascontiguousarray(ar.reshape(4,-1,1024).transpose(1,0,2))
    blob,header=pack(tiles)
    raw=torch.from_numpy(tiles.view(np.int16)).cuda()
    restored=torch.empty_like(raw)
    q=torch.ones(4,128,device='cuda',dtype=torch.bfloat16)
    scratch=torch.empty(len(raw),4,8,device='cuda')
    scores[(len(raw),)](raw,blob,header,q,scratch,restored,15,True,True)
    result=restored.transpose(0,1).reshape(4,n,128).view(torch.bfloat16)
    assert torch.equal(result.view(torch.int16),x[:,:n].cuda().view(torch.int16))
    return torch.cat((result,x[:,n:].cuda()),1)


def native_layout(x):
    # Keep batch 1 and 16 native head slots using copies of the sampled head.
    return x[:,None,:].expand(-1,16,-1).contiguous().unsqueeze(0)


def inspect(t,h,n):
    q=t['q'][h].cuda()
    y=t['y'][h].cuda()
    k=t['k'][h]; v=t['v'][h]
    kd=decode(k,n); vd=decode(v,n)
    k=k.cuda();v=v.cuda()
    result=dict(packed_vs_raw=0,raw_vs_capture=0,fp32_vs_capture=0,compared=y.numel(),worst_abs=0.)
    for stage in range(4):
        kr,vr,ke,ve=[native_layout(z[stage]) for z in (k,v,kd,vd)]
        for pos in range(31):
            q0=q[stage,pos]
            qq=native_layout(q0[None,:])
            end=n+pos+1
            r=flash_attn_func(qq,kr[:,:end],vr[:,:end],causal=False)[0,0,0]
            c=flash_attn_func(qq,ke[:,:end],ve[:,:end],causal=False)[0,0,0]
            target=y[stage,pos]
            p=(k[stage,:end].float() @ q0.float()/128**.5).softmax(0)
            manual=(p @ v[stage,:end].float()).bfloat16()
            def mismatch(a,b):
                return int((a.view(torch.int16)!=b.view(torch.int16)).sum())
            result['packed_vs_raw']+=mismatch(r,c)
            result['raw_vs_capture']+=mismatch(r,target)
            result['fp32_vs_capture']+=mismatch(manual,target)
            result['worst_abs']=max(result['worst_abs'],float((r.float()-target.float()).abs().max()))
    return result


with (out/'results.jsonl').open('x') as f:
    for s,label in enumerate(('train0_0','validation0_0','validation0_1'),1):
        trace=torch.load(out.parent/'traces'/(label+'.pt'),mmap=True,weights_only=True)
        for h in (0,16,32,46):
            row=dict(trace=label,head=h,**inspect(trace,h,trace['prompt'].size(1)))
            print(json.dumps(row),file=f,flush=True)
            print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=3)))
