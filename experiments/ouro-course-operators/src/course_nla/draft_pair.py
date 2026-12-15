"""Variant of 0b11ab6. Only non-emitting readouts change. Execution is inherited."""
import torch
from fast_ouro import decode
from fast_ouro.decode import linear,sdpa,operators,lookup
from fast_ouro.norms import compile_norms
from front_plan import reachable,transition,address,parts
from prefix_panel import Prefill
from fused_guard import update_guard
from pairflow import norm,_gated,_project,bank_index
from partial_restore import Restoring,_snapshot_then_project,_restore_pass_one,_choose_recovery

class EarlyPair(Restoring):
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
            self.old_h1=torch.empty_like(self.h1)
            self.old_k=torch.empty((24,b,16,128),**kw)
            self.old_v=torch.empty_like(self.old_k)
            self.restore_rows=torch.zeros((b,),device='cuda',dtype=torch.bool)
            self.route=torch.zeros(1,device='cuda',dtype=torch.int32)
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

            def run_block(h,depth,pair=False,snapshot=False):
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
                    args=(Q,K,V,keys,values,self.slot,self.scores[j:stop],self.co,self.si,R)
                    if snapshot:
                        _snapshot_then_project[(batch*16,)](*args,self.ahead,self.pred,
                            self.old_k[i],self.old_v[i],self.h1,self.old_h1,
                            c,self.cap,n,b,Q.stride(0),i==0,num_warps=4,enable_fp_fusion=False)
                    else:
                        _project[(batch*16,)](*args,c,self.cap,n,b,orientation,Q.stride(0),
                                             num_warps=4,enable_fp_fusion=False)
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
                update_guard(scores,self.gap,self.reject)

            def kick():
                self.h2.copy_(run_block(run_block(m.model.embed_tokens(self.tokens),0),1))
                self.ahead.copy_(self.draft(self.h2,(1,)))
                guard(self.scores[1::2])
            def complete():
                self.h2.copy_(run_block(self.h1,1))
                self.ahead.copy_(self.draft(self.h2,(1,)))
                guard(self.scores[3::4])
            def restore_complete():
                _restore_pass_one[(24*b*16,)](self.slab[0],self.slab[1],self.slot,
                    self.restore_rows,self.old_k,self.old_v,self.h1,self.old_h1,b,self.cap,
                    num_warps=4)
                complete()
            def lead():
                guess=self.ahead
                v=run_block(torch.cat((self.h2,m.model.embed_tokens(guess)),0),2,True)
                self.h3.copy_(v[:b]);self.h1.copy_(v[b:])
                self.pred.copy_(self.draft(self.h3,(2,)))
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
                    v=run_block(torch.cat((m.model.embed_tokens(self.pred),self.h3),0),0,True,True)
                    self.h1.copy_(v[:b]);target=v[b:]
                    guard(self.scores.view(24,4,b,16)[:,1:3])
                if mode=='keep':
                    joined=m.lm_head(v)
                    logits=joined[:b]
                    self.ahead.copy_(joined[b:].argmax(-1))
                else:logits=m.lm_head(target)
                self.tokens.copy_(logits.argmax(-1))
                if mode=='revise':
                    _choose_recovery[(1,)](self.ahead,self.pred,self.tokens,
                                            self.restore_rows,self.route,b)
                elif mode=='keep':
                    self.miss.copy_((self.pred!=self.tokens).any().reshape(1))
                self.generated.index_copy_(1,self.slot-c,self.tokens)
                self.slot.add_(1)
                return logits,self.pred

            programs=[('kick',kick),('lead',lead),('keep',lambda:advance('keep')),
                      ('revise',lambda:advance('revise')),('complete',complete),
                      ('restore_complete',restore_complete),('last',lambda:advance('last'))]
            for name,fn in programs:
                self.slot.fill_(c);fn()
                self.slot.fill_(c)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):outputs=fn()
                self.stages[name]=(graph,outputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.prefill=getattr(self.draft,'prefill',Prefill)(self.m,b,c,self.banks,1,stream)
        self.builds+=len(self.stages)+1
