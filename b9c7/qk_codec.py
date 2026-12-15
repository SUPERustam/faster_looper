import os
import json
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def scores(R, B, H, Q, O, W, MASK:tl.constexpr, PACK:tl.constexpr, DUMP:tl.constexpr):
    tile = tl.program_id(0)
    x = tl.arange(0,1024)
    if PACK:
        base = tl.load(H + tile*8)
        compressed = tl.load(H + tile*8 + 1)
        if compressed:
            hi = tl.load(B + base + x).to(tl.uint16)
        else:
            hi = tl.full((1024,),0,tl.uint16)
    for i in tl.static_range(4):
        if MASK & (1 << i):
            if PACK:
                if compressed:
                    ptr = tl.load(H + tile*8 + 2+i)
                    low = tl.load(B + ptr + x).to(tl.uint16)
                    if i != 2:
                        flag = (tl.load(B + ptr+1024 + x//8).to(tl.int32) >> (x%8)) & 1
                        pos = tl.cumsum(flag,0)-1
                        lit = tl.load(B + ptr+1152 + pos, mask=flag!=0,other=0)
                        upper = tl.where(flag!=0,lit.to(tl.uint16),hi)
                    else:
                        upper = hi
                    word = (upper << 8) | low
                else:
                    addr = base + (i*1024+x)*2
                    word = (tl.load(B+addr+1).to(tl.uint16)<<8) | tl.load(B+addr).to(tl.uint16)
            else:
                word = tl.load(R + (tile*4+i)*1024+x).to(tl.uint16)
            word = word.to(tl.uint16)
            if DUMP:
                tl.store(W + (tile*4+i)*1024+x,word.to(tl.int16,bitcast=True))
            z = word.to(tl.bfloat16,bitcast=True).to(tl.float32)
            q = tl.load(Q+i*128+x%128).to(tl.float32)
            dots = tl.sum(tl.reshape(z*q,(8,128)),1)
            tl.store(O + (tile*4+i)*8+tl.arange(0,8),dots)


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


def audit(words,q,masks):
    blob,header = pack(words)
    raw = torch.from_numpy(words.view(np.int16)).cuda()
    nt = len(raw)
    dump = torch.zeros_like(raw)
    r = torch.zeros((nt,4,8),device='cuda')
    c = torch.zeros_like(r)
    for mask in masks:
        r.zero_()
        c.zero_()
        scores[(nt,)](raw,blob,header,q,r,dump,mask,False,False)
        scores[(nt,)](raw,blob,header,q,c,dump,mask,True,False)
        assert torch.equal(r.view(torch.int32),c.view(torch.int32)),mask
    scores[(nt,)](raw,blob,header,q,c,dump,15,True,True)
    assert torch.equal(dump,raw)
    return dict(words=raw.numel(),score_elements=8*nt*sum(m.bit_count() for m in masks),
                packed=blob.numel()+4*header.numel(),raw=raw.numel()*2,
                fallback=int((header[:,1]==0).sum()),tiles=nt)


out = Path(os.environ['OUT'])
assert torch.cuda.device_count()==1
# Force both codec paths before exercising native keys.
rng=np.random.default_rng(595)
probe=rng.integers(0,65536,(2,4,1024),dtype=np.uint16)
probe[0]=probe[0,2].copy()
# Restrict synthetic words to finite values to avoid NaN payload differences.
probe &= np.uint16(0xfeff)
check=audit(probe,torch.ones((4,128),dtype=torch.bfloat16,device='cuda'),[1,2,4,8,15])
assert check['fallback']==1,check
print('synthetic',check)
with (out/'results.jsonl').open('x') as f:
    for s,label in enumerate(('train0_0','validation0_0','validation0_1'),1):
        trace=torch.load(out.parent/'traces'/(label+'.pt'),mmap=True,weights_only=True)
        n=trace['prompt'].size(1)
        masks=sorted(set(((trace['slots']>=0)*torch.tensor([1,2,4,8])).sum(1).tolist())-{0})
        for h in (0,16,32,46):
            k=trace['k'][h,:,:n].contiguous().view(torch.int16).numpy().view(np.uint16)
            raw=np.ascontiguousarray(k.reshape(4,-1,1024).transpose(1,0,2))
            q=trace['q'][h,:,0].contiguous().cuda()
            result=audit(raw,q,masks)
            print(json.dumps(dict(trace=label,head=h,**result)),file=f)
            print(label,h,result)
        print('::orx:: '+json.dumps(dict(phase='audit',step=s,of=3)))
