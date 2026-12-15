"""Adaptive four-pass decode with selected-row restore and shared capture streams."""

import torch
from fused_guard import update_guard
import triton
import triton.language as tl

from fast_ouro import decode, forward
from fast_ouro.decode import linear, sdpa, operators
from pairflow import Staggered, bank_index, norm, _gated, _project
from prefix_panel import Prefill


def plan_forced_probe(drafts, vocabulary, min_changed=1):
    """Find a late transition with enough independently changed draft rows."""
    for step in range(len(drafts) - 1, -1, -1):
        early_rows, revised_rows = drafts[step]
        early = [row[0] for row in early_rows]
        revised = [row[0] for row in revised_rows]
        changed = [row for row, (old, new) in enumerate(zip(early, revised)) if old != new]
        if len(changed) < min_changed:
            continue
        row = changed[-1]
        restored = revised.copy()
        restored[row] = early[row]
        # A B4 uncovered probe also has a different row that could be restored.
        bad_row = changed[0]
        uncovered = restored.copy()
        outside = (revised[bad_row] + 1) % vocabulary
        if outside == early[bad_row]:
            outside = (outside + 1) % vocabulary
        uncovered[bad_row] = outside
        return step, row, bad_row, len(changed), restored, uncovered
    return None


@triton.jit
def _snapshot_then_project(Q, K, V, KC, VC, SLOT, GAP, C, S, R,
                           Early, Pred, OldK, OldV, H1, OldH1,
                           ORIGIN: tl.constexpr, LENGTH: tl.constexpr,
                           N: tl.constexpr, B: tl.constexpr, STRIDE: tl.constexpr,
                           SAVE_HIDDEN: tl.constexpr):
    head = tl.program_id(0)
    if head < 16 * B:
        batch_row = head // 16
        if tl.load(Early + batch_row) != tl.load(Pred + batch_row):
            d = tl.arange(0, 128)
            pos = tl.load(SLOT) + 1
            live = (head * LENGTH + pos) * 128 + d
            saved = head * 128 + d
            tl.store(OldK + saved, tl.load(KC + live))
            tl.store(OldV + saved, tl.load(VC + live))
            if SAVE_HIDDEN:
                tl.store(OldH1 + saved, tl.load(H1 + saved))
    # Snapshot loads must finish before the projection can overwrite live KV.
    tl.debug_barrier()
    _project(Q, K, V, KC, VC, SLOT, GAP, C, S, R, ORIGIN, LENGTH, N, B, 1, STRIDE)


@triton.jit
def _choose_recovery(Early, Pred, Actual, Restore, Route, B: tl.constexpr):
    row = tl.arange(0, B)
    actual = tl.load(Actual + row)
    use_new = actual == tl.load(Pred + row)
    use_old = (actual == tl.load(Early + row)) & ~use_new
    tl.store(Restore + row, use_old)
    kick = tl.sum((~(use_new | use_old)).to(tl.int32), 0) > 0
    restore = tl.sum(use_old.to(tl.int32), 0) > 0
    tl.store(Route, tl.where(kick, 2, tl.where(restore, 1, 0)))


@triton.jit
def _restore_pass_one(K, V, SLOT, Mask, OldK, OldV, H1, OldH1,
                        B: tl.constexpr, LENGTH: tl.constexpr):
    block = tl.program_id(0)
    layer = block // (16 * B)
    head = block % (16 * B)
    if tl.load(Mask + head // 16):
        d = tl.arange(0, 128)
        pos = tl.load(SLOT)
        # Pass one occupies bank 4*layer+1 in the unchanged adaptive layout.
        live = (((4 * layer + 1) * 16 * B + head) * LENGTH + pos) * 128 + d
        saved = block * 128 + d
        tl.store(K + live, tl.load(OldK + saved))
        tl.store(V + live, tl.load(OldV + saved))
        if layer == 0:
            h = head * 128 + d
            tl.store(H1 + h, tl.load(OldH1 + h))


class Restoring(Staggered):
    """Reuse the parent layout and maintain an alternate pass-one state for changed rows."""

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
                self.ahead.copy_(m.lm_head(self.h2).argmax(-1))
                guard(self.scores[1::2])
            def complete():
                self.h2.copy_(run_block(self.h1,1))
                self.ahead.copy_(m.lm_head(self.h2).argmax(-1))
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
        self.prefill=Prefill(self.m,b,c,self.banks,1,stream)
        self.builds+=len(self.stages)+1

    @torch.inference_mode()
    def execute(self,ids,c,n,teacher=False,trace=False,trace_routes=False,trace_fallback=False):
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
        self.stages['kick'][0].replay()
        hits=0;logits=[];revisions=0;partial=0
        restores=0;routes=[];drafts=[]
        for t in range(n):
            final=t+1==n
            if final:
                stage=self.stages['last']
            else:
                self.stages['lead'][0].replay()
                if trace_routes:drafts.append(torch.stack((self.ahead,self.pred)).clone())
                revise=self.revise.item()
                revisions+=int(revise)
                stage=self.stages['revise' if revise else 'keep']
            stage[0].replay()
            score,guess=stage[1]
            if trace:logits.append(score.clone())
            if final:break
            if teacher:
                self.tokens.copy_(ids[:,c+t+1:c+t+2])
                if revise:
                    _choose_recovery[(1,)](self.ahead,self.pred,self.tokens,
                                            self.restore_rows,self.route,self.batch)
            if self.force_miss:
                route=2
            elif revise:
                route=self.route.item()
            else:
                miss=not torch.equal(guess,self.tokens) if teacher else self.miss.item()
                route=2*int(miss)
            if trace_routes:routes.append(route)
            if route==2:
                self.stages['kick'][0].replay()
            else:
                hits+=1
                if revise:
                    self.stages['restore_complete' if route==1 else 'complete'][0].replay()
                    restores+=int(route==1)
                    partial+=1
        self.last_revision=revisions
        self.last_partial=partial
        self.last_hits=hits
        self.last_restores=restores
        if trace_routes:
            self.audit_routes=routes
            self.audit_drafts=torch.stack(drafts).cpu().tolist()
        self.last_logits=score
        if self.reject.item():
            if teacher or (trace and not trace_fallback):raise RuntimeError('unsafe barrier in audit')
            self.fallbacks+=1
            x=ids[:,c:c+1];pieces=[]
            for _ in range(n):
                self.last_logits=forward(self.m,x,cache,4).logits
                x=self.last_logits.argmax(-1)
                pieces.append(self.last_logits if trace else x)
            if trace:return torch.cat(pieces,1),cache,self.gap.item()
            return torch.cat(pieces,1),cache
        for bank,dst in zip(self.banks,[cache.key_cache,cache.value_cache]):
            dst[:]=list(bank.rows)
        cache._seen_tokens=c+n
        if trace:return torch.cat(logits,1),cache,self.gap.item()
        return self.generated.clone(),cache
