import os
import json
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl
def pack(raw):
    headers = np.zeros((len(raw),8),np.int32)
    blob = bytearray()
    for t,words in enumerate(raw):
        hi = (words>>8).astype(np.uint8)
        body = bytearray(hi[2].tobytes())
        base = len(blob)
        headers[t,0] = base
        for i in range(4):
            headers[t,2+i] = base+len(body)
            body.extend(words[i].astype(np.uint8).tobytes())
            if i != 2:
                changed = hi[i]!=hi[2]
                body.extend(np.packbits(changed,bitorder='little').tobytes())
                body.extend(hi[i][changed].tobytes())
            body.extend(bytes((-len(body))%32))
        if len(body)<words.nbytes:
            headers[t,1] = 1
            blob.extend(body)
        else:
            blob.extend(words.tobytes())
    return torch.from_numpy(np.frombuffer(blob,np.uint8)).cuda(),torch.from_numpy(headers).cuda()



@triton.jit
def common_plane(blob,hdr,tile,x):
    base=tl.load(hdr+tile*8)
    flag=tl.load(hdr+tile*8+1)
    hi=tl.load(blob+base+x,mask=flag!=0,other=0).to(tl.uint16)
    return base,flag,hi


@triton.jit
def unpack(blob,hdr,base,flag,hi,tile,x,stage:tl.constexpr):
    if flag:
        ptr=tl.load(hdr+tile*8+2+stage)
        low=tl.load(blob+ptr+x).to(tl.uint16)
        if stage != 2:
            changed=(tl.load(blob+ptr+1024+x//8).to(tl.int32)>>(x%8))&1
            index=tl.cumsum(changed,0)-1
            literal=tl.load(blob+ptr+1152+index,mask=changed!=0,other=0)
            upper=tl.where(changed!=0,literal.to(tl.uint16),hi)
        else:
            upper=hi
        word=(upper<<8)|low
    else:
        p=base+2*(stage*1024+x)
        word=(tl.load(blob+p+1).to(tl.uint16)<<8)|tl.load(blob+p).to(tl.uint16)
    return word.to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)


@triton.jit
def partial(K,V,BK,HK,BV,HV,Q,O,T:tl.constexpr,PACK:tl.constexpr):
    tile=tl.program_id(0)
    pos=tl.program_id(1)
    x=tl.arange(0,1024)
    channels=tl.arange(0,128)
    if PACK:
        kb,kf,kh=common_plane(BK,HK,tile,x)
        vb,vf,vh=common_plane(BV,HV,tile,x)
    for i in tl.static_range(4):
        if PACK:
            key=unpack(BK,HK,kb,kf,kh,tile,x,i)
            val=unpack(BV,HV,vb,vf,vh,tile,x,i)
        else:
            key=tl.load(K+(tile*4+i)*1024+x).to(tl.float32)
            val=tl.load(V+(tile*4+i)*1024+x).to(tl.float32)
        q=tl.load(Q+(i*31+pos)*128+x%128).to(tl.float32)
        dots=tl.sum(tl.reshape(key*q,(8,128)),1)*0.08838834764831845
        mx=tl.max(dots,0)
        weights=tl.exp(dots-mx)
        offset=((i*31+pos)*T+tile)*130
        tl.store(O+offset+channels,tl.sum(weights[:,None]*tl.reshape(val,(8,128)),0))
        tl.store(O+offset+128,mx)
        tl.store(O+offset+129,tl.sum(weights,0))


def encode(a,n):
    words=a[:,:n].contiguous().view(torch.int16).numpy().view(np.uint16)
    tiles=np.ascontiguousarray(words.reshape(4,-1,1024).transpose(1,0,2))
    blob,hdr=pack(tiles)
    raw=torch.from_numpy(tiles.view(np.int16)).cuda().view(torch.bfloat16)
    return raw,blob,hdr


def evaluate(trace,h,n):
    k,bk,hk=encode(trace['k'][h],n)
    v,bv,hv=encode(trace['v'][h],n)
    q=trace['q'][h].cuda().contiguous()
    y=trace['y'][h].cuda()
    tail_k,tail_v=[trace[a][h,:,n:].cuda().float() for a in ('k','v')]
    scores=q.float()@tail_k.transpose(1,2)/128**.5
    future=torch.ones(31,31,dtype=torch.bool,device='cuda').triu(1)
    scores=scores.masked_fill(future,-torch.inf)
    tm=scores.max(-1).values
    tw=(scores-tm[:,:,None]).exp()
    tv=tw@tail_v
    outputs=[]
    for packed in (False,True):
        stat=torch.empty((4,31,len(k),130),device='cuda')
        partial[(len(k),31)](k,v,bk,hk,bv,hv,q,stat,len(k),packed,enable_fp_fusion=False)
        mx=torch.maximum(stat[...,128].max(-1).values,tm)
        scale=(stat[...,128]-mx[:,:,None]).exp()
        ts=(tm-mx).exp()
        den=(scale*stat[...,129]).sum(-1)+ts*tw.sum(-1)
        num=(scale[...,None]*stat[...,:128]).sum(-2)+ts[...,None]*tv
        outputs.append((num/den[...,None]).bfloat16())
    r,c=outputs
    def bad(a,b):return int((a.view(torch.int16)!=b.view(torch.int16)).sum())
    return dict(compared=y.numel(),codec_bad=bad(r,c),raw_native_bad=bad(r,y),packed_native_bad=bad(c,y),
                worst_abs=float((c.float()-y.float()).abs().max()),scratch_bytes=stat.numel()*4)


out=Path(os.environ['OUT'])
assert torch.cuda.device_count()==1
with (out/'results.jsonl').open('x') as f:
    for s,label in enumerate(('train0_0','validation0_0','validation0_1'),1):
        trace=torch.load(out.parent/'traces'/(label+'.pt'),mmap=True,weights_only=True)
        for h in (0,16,32,46):
            row=dict(trace=label,head=h,**evaluate(trace,h,trace['prompt'].size(1)))
            print(json.dumps(row),file=f,flush=True)
            print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=3)))
