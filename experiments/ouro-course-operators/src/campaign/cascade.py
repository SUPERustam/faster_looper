"""Variable-width four-pass solve with an in-place, bounded KV correction band."""
import torch
from fused_guard import update_guard
import triton
import triton.language as tl
from prefix_panel import Prefill
from fast_ouro import decode,Decoder,forward
from fast_ouro.decode import linear,sdpa,operators,lookup
from fast_ouro.norms import compile_norms
from fast_ouro.kernels import _bf

from front_plan import reachable,transition,address,parts
# BANK[d] is the physical bank index for a token with d completed passes.
BANK=(1, 2, 0, 3)
WIDTH=4
DEFER=False
JOINT=True

def bank_index(j,layers=24):
    return (j%layers)*4+BANK[j//layers]

class LogicalBank:
    def __init__(self,t):
        self.rows=tuple(t[bank_index(i)] for i in range(len(t)))
    def __getitem__(self,key):
        layer,*indices=key
        return self.rows[layer][tuple(indices)]

def norm(x,w,b,res=None,w2=None):
    """Match the tree width to the logical request batch, not the physical row count."""
    rows=x.numel()//2048
    width={1:512,4:128}[b]
    assert x.is_contiguous() and x.size(-1)==2048 and rows in (b,2*b,3*b,4*b)
    ptr=lambda t:t.data_ptr()
    stream=torch.cuda.current_stream().cuda_stream
    y=torch.empty_like(x)
    if res is None:
        rc=compile_norms().single(ptr(x),ptr(w),ptr(y),None,rows,width,stream)
        if rc:raise RuntimeError(rc)
        return y
    assert res.shape==x.shape and res.is_contiguous()
    z=torch.empty_like(x)
    rc=compile_norms().pair(ptr(x),ptr(w),ptr(y),ptr(w2),ptr(z),ptr(res),rows,width,stream)
    if rc:raise RuntimeError(rc)
    return y,z

@triton.jit
def _project(Q,K,V,KC,VC,SLOT,GAP,C,S,R,ORIGIN:tl.constexpr,LENGTH:tl.constexpr,
             N:tl.constexpr,B:tl.constexpr,BANKS:tl.constexpr,OFFS:tl.constexpr,CLEAR:tl.constexpr,STRIDE:tl.constexpr):
    row=tl.program_id(0)
    d=tl.arange(0,128)
    group=row//(16*B)
    bank=(BANKS>>(2*group))&3
    relative=(OFFS>>(2*group))&3
    pos=tl.load(SLOT)+relative.to(tl.int64)
    base=row//16*STRIDE+(row%16)*128
    start=(bank*B*16+row%(B*16))*128*LENGTH
    cbase=(pos-ORIGIN)*128
    q=tl.load(Q+base+d).to(tl.float32)
    k=tl.load(K+base+d).to(tl.float32)
    v=tl.load(V+base+d)
    xp=tl.load(Q+base+(d^64)).to(tl.float32)
    kp=tl.load(K+base+(d^64)).to(tl.float32)
    c=tl.load(C+cbase+d).to(tl.float32)
    s=tl.load(S+cbase+d).to(tl.float32)
    q=_bf(_bf(q*c)+_bf(xp*s))
    k=_bf(_bf(k*c)+_bf(kp*s))
    tl.store(R+row*128+d,q)
    tl.store(KC+start+pos*128+d,k)
    tl.store(VC+start+pos*128+d,v)
    # A revision can leave younger rows in THIS bank. The gap protects
    # only a prescribed 16-word K suffix and zero V. Restore the rest
    # of each stale column before attention. No older bank is copied.
    for shift in tl.static_range(1,CLEAR+1):
        col=pos+shift
        tl.store(KC+start+col*128+d,0.,mask=(col<LENGTH)&(d>=16))
        tl.store(VC+start+col*128+d,0.,mask=(col<LENGTH)&(d>=0))
    ghost=tl.where(d<16,-1073741824.0*q,0.)
    margin=tl.sum(q*(k-ghost),0)
    radius=tl.sum(tl.abs(q)*(tl.abs(k)+tl.abs(ghost)),0)
    tl.store(GAP+row,(margin-0.000030517578125*radius)*0.08838834764831845)
    u=tl.arange(0,16)
    q0=tl.load(Q+base+u).to(tl.float32)
    q1=tl.load(Q+base+u+64).to(tl.float32)
    c0=tl.load(C+cbase+u).to(tl.float32)
    s0=tl.load(S+cbase+u).to(tl.float32)
    projected=_bf(_bf(q0*c0)+_bf(q1*s0))*(-1073741824.0)
    t=ORIGIN+tl.arange(0,N)
    tl.store(KC+start+t[:,None]*128+u[None,:],projected[None,:],mask=(t[:,None]>pos))

@triton.jit
def _gated(G,U,Table,Y):
    off=tl.program_id(0)*512+tl.arange(0,512)
    idx=off+(off//5632)*5632
    word=tl.load(G+idx).to(tl.uint16,bitcast=True).to(tl.int32)
    x=tl.load(Table+word).to(tl.float32)
    y=tl.load(U+idx).to(tl.float32)
    tl.store(Y+off,x*y)

class Frontier(Decoder):
    """Fixed-shape, inference-only four-pass generation. One model, one owner stream.
    Return IDs are owned. Cache tensors belong to the decoder until the next request.
    The input includes the seed after the one-time prefill. Never pad or mask.
    """
    advance_feedback=None

    def __init__(self,m,batch,capacity):
        super().__init__(m,batch,capacity,tile=32)
        assert len(m.model.layers)==24 and batch in (1,4)
        self.banks=tuple(LogicalBank(t) for t in self.slab)
        self.origin=capacity-32
        self.stages={}
        self.last_hits=0
        self.force_miss=False
        self.force_reject=False
        self.diagnostics={'permutation':[bank_index(i) for i in range(96)]}
        assert sorted(self.diagnostics['permutation'])==list(range(96))

    @torch.inference_mode()
    def warm(self,c,n):
        if self.stream!=torch.cuda.current_stream() or self.slab.device.index!=torch.cuda.current_device():
            raise RuntimeError("Run on the model device and original CUDA stream")
        if (self.batch,c) not in ((1,512),(1,8192),(4,512)):
            raise ValueError("Unsupported batch or prompt length")
        if c!=self.origin or n!=32 or c%32 or self.cap!=c+n:raise ValueError((c,n,self.cap))
        if self.stages:return
        m=self.m; b=self.batch
        ops=operators(m)
        if not hasattr(m,'gate_table'):m.gate_table=decode.make()
        # Graph capture runs serially on one dedicated inference model.
        # Share the cuBLAS stream workspace between decode and prefill builds.
        if not hasattr(m,'_ouro_build_streams'):
            m._ouro_build_streams=(torch.cuda.Stream(),torch.cuda.Stream())
        stream,self.side=m._ouro_build_streams
        if not hasattr(m,'_front_sides'):
            m._front_sides=[self.side,torch.cuda.Stream(),torch.cuda.Stream()]
        sides=m._front_sides
        states=sorted({dims for t,dims in reachable(n,WIDTH) if dims})
        self.diagnostics.update(width=WIDTH,stages=len(states),bank_order=BANK,defer=DEFER,joint=JOINT)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            kw=dict(device='cuda',dtype=torch.bfloat16)
            self.slot=torch.tensor([c],device='cuda')
            self.tokens=torch.zeros(b,1,dtype=torch.long,device='cuda')
            self.generated=torch.empty(b,n,dtype=torch.long,device='cuda')
            self.inp=torch.zeros((4,b,1),device='cuda',dtype=torch.long)
            self.hs=torch.zeros((4,b,1,2048),**kw)
            self.truth=torch.zeros((b,n+1),device='cuda',dtype=torch.long)
            self.ordinal=torch.arange(1,5,device='cuda')
            self.forcing=torch.zeros(1,device='cuda',dtype=torch.bool)
            self.cut=torch.zeros_like(self.forcing)
            self.reject=torch.zeros_like(self.forcing)
            self.gap=torch.full((1,),float('inf'),device='cuda')
            self.scores=torch.empty((24,4*b*16),device='cuda',dtype=torch.float32)
            self.co=torch.empty((n,128),**kw);self.si=torch.empty_like(self.co)
            h=m.model.embed_tokens(self.tokens)
            for t in range(n):
                theta=torch.tensor([[c+t]],device='cuda')
                cos,sin=m.model.rotary_emb(h,theta)
                self.co[t].copy_(cos.flatten());self.si[t].copy_(sin.flatten())
            self.si[:,:64].neg_()

            def run_block(h,dims):
                physical,banks,bb,pp=address(dims,BANK)
                groups=parts(banks,JOINT and b==1 and c==512)
                batch=b*len(dims)
                a=norm(h,ops[0][0],b)
                for i,(w,q,k,v,o,w2,w3,g,u,z,w4) in enumerate(ops):
                    Q,K,V=linear(a,m.row_views[i][0]).chunk(3,-1)
                    keys=self.slab[0,4*i:4*i+4]
                    values=self.slab[1,4*i:4*i+4]
                    R=torch.empty((batch,16,1,128),**kw)
                    _project[(batch*16,)](Q,K,V,keys,values,self.slot,self.scores[i],self.co,
                        self.si,R,c,self.cap,n,b,bb,pp,max(0,WIDTH-2),Q.stride(0),num_warps=4,enable_fp_fusion=False)
                    def attend(first,stop,stride):
                        if stop==first+1:
                            kview=keys[banks[first]]
                            vview=values[banks[first]]
                        else:
                            assert b==1
                            sel=slice(banks[first],banks[stop-1]+1,stride)
                            kview=keys[sel,0]
                            vview=values[sel,0]
                        return sdpa(R[first*b:stop*b],kview,vview,scale=128**-0.5,enable_gqa=True)
                    parallel=[]
                    for side,group in zip(sides,groups[1:]):
                        side.wait_stream(stream)
                        with torch.cuda.stream(side):
                            parallel.append(attend(*group))
                    y=attend(*groups[0])
                    for j in range(len(parallel)):stream.wait_stream(sides[j])
                    if parallel:y=torch.cat([y]+parallel)
                    h,a=norm(linear(y.transpose(1,2).contiguous().view_as(h),o),w2,b,h,w3)
                    gate,up=linear(a,m.row_views[i][1]).chunk(2,-1)
                    activation=torch.empty((batch,1,5632),**kw)
                    _gated[(batch*11,)](gate,up,m.gate_table,activation,num_warps=4)
                    nxt=m.model.norm.weight if i==23 else ops[i+1][0]
                    h,a=norm(linear(activation,z),w4,b,h,nxt)
                return a

            def guard(scores):
                update_guard(scores,self.gap,self.reject)

            feedback=self.advance_feedback
            def advance(dims):
                # Compute every live position once in physical order. Snapshot
                # all predecessor IDs before reuse of the four state slots.
                physical=address(dims,BANK)[0]
                prior=torch.stack([self.inp[d] for d in dims]) if feedback is None else None
                live=[m.model.embed_tokens(self.inp[0]) if d==0 else self.hs[d] for d in physical]
                v=run_block(torch.cat(live),dims)
                guard(self.scores[:,:len(dims)*b*16])
                all_scores=m.lm_head(v)
                guesses=all_scores.argmax(-1).view(len(dims),b,1)
                if feedback is not None:
                    row=physical.index(3) if dims[0]==3 else None
                    score=all_scores[row*b:(row+1)*b] if row is not None else None
                    return score,feedback(dims,physical,v,guesses)
                ordered=[guesses[physical.index(d)] for d in dims]
                score=None
                for j,d in enumerate(dims):
                    start=physical.index(d)*b
                    if d==3:
                        score=all_scores[start:start+b]
                        self.generated.index_copy_(1,self.slot-c,ordered[0])
                        truth=torch.index_select(self.truth,1,self.slot-c+1)
                        ordered[0]=torch.where(self.forcing,truth,ordered[0])
                        self.slot.add_(1)
                    else:
                        self.hs[d+1].copy_(v[start:start+b])
                        self.inp[d+1].copy_(prior[j])
                preds=torch.stack(ordered)
                count=len(dims)
                if count==1:
                    self.inp[0].copy_(preds[0])
                    return score,None
                contradict=(preds[:-1]!=prior[1:]).any(dim=(1,2))
                # Optionally postpone a depth-two amendment until depth three.
                # A fourth-pass disagreement must always invalidate the suffix.
                if DEFER and 1 in dims[:-1]:contradict[dims.index(1)].fill_(False)
                k=torch.where(contradict,self.ordinal[:count-1],count).amin()
                k=torch.where(self.cut,1,k)
                self.inp[0].copy_(torch.index_select(preds,0,k-1)[0])
                return score,k
            for name in states:
                self.slot.fill_(c);advance(name)
                self.slot.fill_(c)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):outputs=advance(name)
                self.stages[name]=(graph,outputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.prefill=Prefill(self.m,b,c,self.banks,1,stream)
        self.builds+=len(self.stages)+1

    @torch.inference_mode()
    def execute(self,ids,c,n,teacher=False,trace=False):
        lengths=(c+n,c+n+1) if teacher else (c+1,)
        if ids.ndim!=2 or ids.size(0)!=self.batch or ids.size(1) not in lengths:
            raise ValueError("Invalid input shape for the requested prefill and continuation")
        if ids.device!=self.slab.device or ids.dtype!=torch.long:
            raise ValueError("Expected int64 IDs on the model CUDA device")
        self.warm(c,n)
        self.slab[:,:,:,:,c:].zero_()
        cache=self.prefill(ids[:,:c])
        self.slot.fill_(c);self.inp[0].copy_(ids[:,c:c+1])
        self.reject.fill_(self.force_reject);self.gap.fill_(float('inf'))
        self.forcing.fill_(teacher);self.cut.fill_(self.force_miss)
        if teacher:self.truth[:,:n].copy_(ids[:,c:c+n])
        dims=(0,);t=0
        hits=0;logits=[];revisions=0;partial=0;waves=0;rows=0
        while t<n:
            graph,(value,route)=self.stages[dims]
            graph.replay()
            k=int(route.item()) if route is not None else 1
            waves+=1;rows+=len(dims)
            if k<len(dims):revisions+=1
            if dims[0]==3:
                score=value
                if trace:logits.append(score.clone())
                hits+=int(k>1)
                partial+=int(k>1 and dims[1]==0)
            t,dims=transition(t,dims,k,n,WIDTH)
        self.last_waves=waves
        self.last_rows=rows
        self.last_revision=revisions
        self.last_partial=partial
        self.last_hits=hits
        self.last_logits=score
        if self.reject.item():
            if trace or teacher:raise RuntimeError('unsafe barrier in audit')
            self.fallbacks+=1
            x=ids[:,c:c+1];pieces=[]
            for _ in range(n):
                self.last_logits=forward(self.m,x,cache,4).logits
                x=self.last_logits.argmax(-1)
                pieces.append(x)
            return torch.cat(pieces,1),cache
        for bank,dst in zip(self.banks,[cache.key_cache,cache.value_cache]):
            dst[:]=list(bank.rows)
        cache._seen_tokens=c+n
        if trace:return torch.cat(logits,1),cache,self.gap.item()
        return self.generated.clone(),cache

    @torch.inference_mode()
    def request(self,ids,n=32):
        if ids.ndim!=2:raise ValueError("Prompt must be a matrix")
        return self.execute(ids,ids.size(1)-1,n)
