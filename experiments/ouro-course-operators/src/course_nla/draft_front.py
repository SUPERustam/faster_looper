"""Variant of 0b11ab6. Only non-emitting readouts change. Execution is inherited."""
import torch
from fast_ouro import decode
from fast_ouro.decode import linear,sdpa,operators,lookup
from fast_ouro.norms import compile_norms
from front_plan import reachable,transition,address,parts
from prefix_panel import Prefill
from fused_guard import update_guard
from front_feedback import FusedFrontier
from cascade import norm,_gated,_project,BANK,DEFER,JOINT,WIDTH

class EarlyFront(FusedFrontier):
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
                if dims[0]!=3:
                    assert 3 not in physical and feedback is not None
                    early=self.draft(v,physical).view(len(dims),b,1)
                    return None,feedback(dims,physical,v,early)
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
        self.prefill=getattr(self.draft,'prefill',Prefill)(self.m,b,c,self.banks,1,stream)
        self.builds+=len(self.stages)+1
