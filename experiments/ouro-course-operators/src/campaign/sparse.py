"""Projected separators for inactive KV rows. All live operands retain native order."""
from functools import partial
from fast_ouro import Decoder
from fast_ouro import decode
from fast_ouro.kernels import _bf
import triton
import triton.language as tl
import torch

@triton.jit
def _project(Q,K,V,KC,VC,SLOT,GAP,C,S,R,ORIGIN:tl.constexpr,LENGTH:tl.constexpr,
             N:tl.constexpr,D:tl.constexpr,LAZY:tl.constexpr):
    row=tl.program_id(0)
    d=tl.arange(0,128)
    pos=tl.load(SLOT)
    base=row*128
    start=base*LENGTH
    q=tl.load(Q+base+d).to(tl.float32)
    k=tl.load(K+base+d).to(tl.float32)
    v=tl.load(V+base+d)
    xp=tl.load(Q+base+(d^64)).to(tl.float32)
    kp=tl.load(K+base+(d^64)).to(tl.float32)
    c=tl.load(C+d).to(tl.float32)
    s=tl.load(S+d).to(tl.float32)
    q=_bf(_bf(q*c)+_bf(xp*s))
    k=_bf(_bf(k*c)+_bf(kp*s))
    tl.store(R+base+d,q)
    tl.store(KC+start+pos*128+d,k)
    tl.store(VC+start+pos*128+d,v)
    # The current live key witnesses at least this much softmax separation.
    # BF16 RoPE products already rounded. Power-of-two scaling is exact for normal inputs.
    ghost=tl.where(d<D,-1073741824.0*q,0.)
    margin=tl.sum(q*(k-ghost),0)
    radius=tl.sum(tl.abs(q)*(tl.abs(k)+tl.abs(ghost)),0)
    proposed=(margin-0.000030517578125*radius)*0.08838834764831845
    if LAZY:
        # The last row is a witness for the whole suffix. The entire inactive
        # prefix is cleared once per call, so the first step always refreshes.
        saved=tl.load(KC+start+(ORIGIN+N-1)*128+d,mask=(d<D)&(pos<ORIGIN+N-1),other=0.).to(tl.float32)
        old=tl.sum(q*(k-saved),0)
        bound=tl.sum(tl.abs(q)*(tl.abs(k)+tl.abs(saved)),0)
        prev=(old-0.000030517578125*bound)*0.08838834764831845
        reuse=(prev>256.)&(prev<1.e30)
        tl.store(GAP+row,tl.where(reuse,prev,proposed))
    else:
        reuse=False
        tl.store(GAP+row,proposed)
    if D==128:
        t=ORIGIN+tl.arange(0,N)
        tl.store(KC+start+t[:,None]*128+d[None,:],ghost[None,:],mask=(t[:,None]>pos))
    else:
        # Load the fixed D components in a layout independent of the full RoPE vector.
        u=tl.arange(0,D)
        q0=tl.load(Q+base+u).to(tl.float32)
        q1=tl.load(Q+base+u+64).to(tl.float32)
        c0=tl.load(C+u).to(tl.float32)
        s0=tl.load(S+u).to(tl.float32)
        projected=_bf(_bf(q0*c0)+_bf(q1*s0))*(-1073741824.0)
        t=ORIGIN+tl.arange(0,N)
        if LAZY:
            if not reuse:
                tl.store(KC+start+t[:,None]*128+u[None,:],projected[None,:],mask=(t[:,None]>pos))
        else:
            tl.store(KC+start+t[:,None]*128+u[None,:],projected[None,:],mask=(t[:,None]>pos))

def append(q,k,v,keys,values,slot,gap,c,s,r,origin,n,D,lazy):
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    _project[(gap.numel(),)](q,k,v,keys,values,slot,gap,c,s,r,origin,keys.stride(1)//128,n,D,lazy,
                             num_warps=4,enable_fp_fusion=False)

class Projected(Decoder):
    def __init__(self,m,batch,capacity,mode):
        super().__init__(m,batch,capacity)
        self.mode=mode
        self.width=128 if mode=='witness' else 16
        self.op=partial(append,D=self.width,lazy=(mode=='lazy'))

    def warm(self,c,n):
        previous=decode.append
        try:
            decode.append=self.op
            super().warm(c,n)
        finally:
            decode.append=previous

    def clear_keys(self,c,n):
        if self.width!=128:
            end=((c+n+self.tile-1)//self.tile)*self.tile
            self.slab[0,:,:,:,c:end].zero_()

    @torch.inference_mode()
    def request(self,ids,n):
        c=ids.shape[1]-1
        self.warm(c,n)
        self.clear_keys(c,n)
        return super().request(ids,n)
