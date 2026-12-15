"""Adaptive four-loop execution with paired output products and independent attention reductions."""
import torch
import triton
import triton.language as tl
from prefix_panel import Prefill
from fast_ouro import decode,Decoder,forward
from fast_ouro.decode import linear,sdpa,operators,lookup
from fast_ouro.norms import compile_norms
from fast_ouro.kernels import _bf

def bank_index(j,layers=24):
    # All cross-depth edges 3-1, 1-4 and 4-2 are unit-stride views.
    return (j%layers)*4+(1,3,0,2)[j//layers]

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
    assert x.is_contiguous() and x.size(-1)==2048 and rows in (b,2*b)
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
             N:tl.constexpr,B:tl.constexpr,PAIR:tl.constexpr,STRIDE:tl.constexpr):
    row=tl.program_id(0)
    d=tl.arange(0,128)
    pos=tl.load(SLOT)
    if PAIR==1:
        pos=pos+(row<16*B).to(tl.int64)
    elif PAIR==2:
        pos=pos+(row>=16*B).to(tl.int64)
    base=row//16*STRIDE+(row%16)*128
    start=row*128*LENGTH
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

class Staggered(Decoder):
    """Fixed-shape, inference-only four-pass generation. One model, one owner stream.
    Return IDs are owned. Cache tensors belong to the decoder until the next request.
    The input includes the seed after the one-time prefill. Never pad or mask.
    """
    serial=False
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
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            kw=dict(device='cuda',dtype=torch.bfloat16)
            self.slot=torch.tensor([c],device='cuda')
            self.tokens=torch.zeros(b,1,dtype=torch.long,device='cuda')
            self.generated=torch.empty(b,n,dtype=torch.long,device='cuda')
            self.ahead=torch.zeros_like(self.tokens)
            self.h2=torch.zeros(b,1,2048,**kw)
            self.h1=torch.zeros_like(self.h2)
            self.h3=torch.zeros_like(self.h2)
            self.pred=torch.zeros_like(self.tokens)
            self.revise=torch.zeros(1,device='cuda',dtype=torch.bool)
            self.reject=torch.zeros(1,device='cuda',dtype=torch.bool)
            self.miss=torch.zeros_like(self.reject)
            self.gap=torch.full((1,),float('inf'),device='cuda')
            self.scores=torch.empty((4*24,b,16),device='cuda',dtype=torch.float32)
            self.co=torch.empty((n,128),**kw);self.si=torch.empty_like(self.co)
            h=m.model.embed_tokens(self.tokens)
            for t in range(n):
                theta=torch.tensor([[c+t]],device='cuda')
                cos,sin=m.model.rotary_emb(h,theta)
                self.co[t].copy_(cos.flatten());self.si[t].copy_(sin.flatten())
            self.si[:,:64].neg_()

            def run_block(h,depth,pair=False):
                # Adjacent edges alternate orientation: slots 1 and 3 hold the provisional stream.
                orientation=(1 if depth==0 else 2) if pair else 0
                batch=b*(1+int(pair))
                a=norm(h,ops[0][0],b)
                for i,(w,q,k,v,o,w2,w3,g,u,z,w4) in enumerate(ops):
                    Q,K,V=linear(a,m.row_views[i][0]).chunk(3,-1)
                    j=bank_index(depth*24+i)
                    stop=j+1+int(pair)
                    keys=self.slab[0,j:stop].flatten(0,1)
                    values=self.slab[1,j:stop].flatten(0,1)
                    R=torch.empty((batch,16,1,128),**kw)
                    _project[(batch*16,)](Q,K,V,keys,values,self.slot,self.scores[j:stop],self.co,
                        self.si,R,c,self.cap,n,b,orientation,Q.stride(0),num_warps=4,enable_fp_fusion=False)
                    if pair and (b>1 or c>512):
                        self.side.wait_stream(stream)
                        with torch.cuda.stream(self.side):
                            right=sdpa(R[b:],keys[b:],values[b:],scale=128**-0.5,enable_gqa=True)
                        left=sdpa(R[:b],keys[:b],values[:b],scale=128**-0.5,enable_gqa=True)
                        stream.wait_stream(self.side)
                        y=torch.cat((left,right))
                    else:
                        y=sdpa(R,keys,values,scale=128**-0.5,enable_gqa=True)
                    h,a=norm(linear(y.transpose(1,2).contiguous().view_as(h),o),w2,b,h,w3)
                    gate,up=linear(a,m.row_views[i][1]).chunk(2,-1)
                    activation=torch.empty((batch,1,5632),**kw)
                    _gated[(batch*11,)](gate,up,m.gate_table,activation,num_warps=4)
                    nxt=m.model.norm.weight if i==23 else ops[i+1][0]
                    h,a=norm(linear(activation,z),w4,b,h,nxt)
                return a

            def guard(scores):
                gap=scores.amin()
                self.gap.copy_(torch.minimum(self.gap,gap))
                self.reject.logical_or_(~((gap>256)&gap.isfinite()))

            def kick():
                self.h2.copy_(run_block(run_block(m.model.embed_tokens(self.tokens),0),1))
                self.ahead.copy_(m.lm_head(self.h2).argmax(-1))
                guard(self.scores[1::2])
            def complete():
                self.h2.copy_(run_block(self.h1,1))
                self.ahead.copy_(m.lm_head(self.h2).argmax(-1))
                guard(self.scores[3::4])
            def lead():
                guess=self.ahead
                v=run_block(torch.cat((self.h2,m.model.embed_tokens(guess)),0),2,True)
                self.h3.copy_(v[:b]);self.h1.copy_(v[b:])
                self.pred.copy_(m.lm_head(self.h3).argmax(-1))
                self.revise.copy_((guess!=self.pred).any().reshape(1))
                guard(self.scores.view(24,4,b,16)[:,:2])

            def advance(mode):
                if mode=='last':
                    target=run_block(run_block(self.h2,2),3)
                    guard(self.scores[::2])
                elif mode=='keep':
                    v=run_block(torch.cat((self.h3,self.h1),0),3,True)
                    target=v[:b];self.h2.copy_(v[b:])
                    guard(self.scores.view(24,4,b,16)[:,2:])
                else:
                    # Recompute only next loop one using the corrected third-loop draft.
                    v=run_block(torch.cat((m.model.embed_tokens(self.pred),self.h3),0),0,True)
                    self.h1.copy_(v[:b]);target=v[b:]
                    guard(self.scores.view(24,4,b,16)[:,1:3])
                if mode=='keep':
                    joined=m.lm_head(v)
                    logits=joined[:b]
                    self.ahead.copy_(joined[b:].argmax(-1))
                else:logits=m.lm_head(target)
                self.tokens.copy_(logits.argmax(-1))
                if mode!='last':self.miss.copy_((self.pred!=self.tokens).any().reshape(1))
                self.generated.index_copy_(1,self.slot-c,self.tokens)
                self.slot.add_(1)
                return logits,self.pred

            def serial():
                h=m.model.embed_tokens(self.tokens)
                for depth in range(4):
                    h=run_block(h,depth)
                logits=m.lm_head(h)
                self.tokens.copy_(logits.argmax(-1))
                self.generated.index_copy_(1,self.slot-c,self.tokens)
                self.slot.add_(1)
                guard(self.scores)
                return logits,None

            programs=[('serial',serial)] if self.serial else [('kick',kick),('lead',lead),('keep',lambda:advance('keep')),
                            ('revise',lambda:advance('revise')),('complete',complete),
                            ('last',lambda:advance('last'))]
            for name,fn in programs:
                self.slot.fill_(c);fn()
                self.slot.fill_(c)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):outputs=fn()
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
        self.slot.fill_(c);self.tokens.copy_(ids[:,c:c+1])
        self.reject.fill_(self.force_reject);self.gap.fill_(float('inf'))
        if not self.serial:self.stages['kick'][0].replay()
        hits=0;logits=[];revisions=0;partial=0
        for t in range(n):
            final=t+1==n
            if self.serial:stage=self.stages['serial']
            elif final:stage=self.stages['last']
            else:
                self.stages['lead'][0].replay()
                revise=self.revise.item()
                revisions+=int(revise)
                stage=self.stages['revise' if revise else 'keep']
            stage[0].replay()
            score,guess=stage[1]
            if trace:logits.append(score.clone())
            if final:break
            if teacher:
                self.tokens.copy_(ids[:,c+t+1:c+t+2])
                if self.serial:continue
                miss=not torch.equal(guess,self.tokens)
            elif self.serial:continue
            else:miss=self.miss.item()
            if miss or self.force_miss:
                self.stages['kick'][0].replay()
            else:
                hits+=1
                if revise:
                    self.stages['complete'][0].replay()
                    partial+=1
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

class Serial(Staggered):
    """Matched no-speculation control. One captured four-loop graph per step."""
    serial=True
