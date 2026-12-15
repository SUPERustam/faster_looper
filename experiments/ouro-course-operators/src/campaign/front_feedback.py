"""Batch-one routing after the original LM head and native argmax."""

import torch
import triton
import triton.language as tl

from cascade import DEFER, Frontier
from ouro_four import Hybrid


def pack_fields(items):
    return sum(value << (2*index) for index,value in enumerate(items))


@triton.jit
def _feedback(INPUT, HIDDEN, NEXT_HIDDEN, GUESSES, TRUTH, TEACHER, CUT, SLOT,
              GENERATED, ROUTE, ORIGIN: tl.constexpr, COUNT: tl.constexpr,
              DEPTHS: tl.constexpr, ROWS: tl.constexpr, EMIT: tl.constexpr,
              DEFER_SECOND: tl.constexpr):
    order=tl.arange(0,4)
    valid=order<COUNT
    depth=(DEPTHS>>(2*order))&3
    physical=(ROWS>>(2*order))&3
    old_input=tl.load(INPUT+depth,valid,0)
    prediction=tl.load(GUESSES+physical,valid,0)
    if EMIT:
        pos=tl.load(SLOT)
        index=pos-ORIGIN
        emitted=tl.load(GUESSES+(ROWS&3))
        if tl.load(TEACHER):
            prediction=tl.where(order==0,tl.load(TRUTH+index+1),prediction)

    if COUNT>1:
        has_successor=order<COUNT-1
        next_depth=(DEPTHS>>(2*(order+1)))&3
        current=tl.load(INPUT+next_depth,has_successor,0)
        mismatch=has_successor & (prediction!=current)
        if DEFER_SECOND:
            mismatch=mismatch & (depth!=1)
        retained=tl.min(tl.where(mismatch,order+1,COUNT),axis=0)
        retained=tl.where(tl.load(CUT),1,retained)
        tl.store(ROUTE,retained)
    else:
        retained=1
    next_input=tl.sum(tl.where(order==retained-1,prediction,0),axis=0)

    # One CTA snapshots all live inputs before changing their depth slots.
    tl.debug_barrier()
    move=valid & (depth<3)
    tl.store(INPUT+depth+1,old_input,move)
    tl.store(INPUT,next_input)
    columns=tl.arange(0,2048)
    values=tl.load(NEXT_HIDDEN+physical[:,None]*2048+columns[None,:],move[:,None],0)
    tl.store(HIDDEN+(depth[:,None]+1)*2048+columns[None,:],values,move[:,None])
    if EMIT:
        tl.store(GENERATED+index,emitted)
        tl.store(SLOT,pos+1)


class FusedFrontier(Frontier):
    def advance_feedback(self,dims,physical,states,guesses):
        route=torch.empty_like(self.slot)
        _feedback[(1,)](self.inp,self.hs,states,guesses,self.truth,self.forcing,self.cut,
                        self.slot,self.generated,route,self.origin,len(dims),
                        pack_fields(dims),pack_fields(physical.index(d) for d in dims),
                        dims[0]==3,DEFER,num_warps=4)
        return route if len(dims)>1 else None


def FusedHybrid(model,batch,capacity):
    if batch==1:
        return FusedFrontier(model,batch,capacity)
    return Hybrid(model,batch,capacity)
