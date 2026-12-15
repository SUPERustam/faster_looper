from branch import *
from branch import _rot
@triton.jit
def _append(QKV,POS,COS,SIN,Q,K,V,SK,SV,W:tl.constexpr):
    bh=tl.program_id(0)
    d=tl.arange(0,128)
    flip=(d+64)%128
    h=bh%16
    p=bh//16
    j=tl.load(POS+p)
    c=tl.load(COS+j*128+d).to(tl.float32)
    s=tl.load(SIN+j*128+d).to(tl.float32)*tl.where(d<64,-1.,1.)
    # Every active position j advances by at most one. Older private
    # positions either remain shared or have been discarded. Complete
    # only j-1 from the latest primary after any sibling promotion.
    start=bh*W*4096
    prev=start+tl.maximum(0,j-1)*128+d
    u=tl.load(K+prev)
    v=tl.load(V+prev)
    for a in tl.static_range(W):
        t=(p*W+a)*6144+h*128
        q=tl.load(QKV+t+d).to(tl.float32)
        qr=tl.load(QKV+t+flip).to(tl.float32)
        k=tl.load(QKV+t+2048+d).to(tl.float32)
        kr=tl.load(QKV+t+2048+flip).to(tl.float32)
        val=tl.load(QKV+t+4096+d)
        tl.store(Q+(bh*W+a)*128+d,_rot(q,qr,c,s))
        dest=start+a*4096+j*128+d
        rk=_rot(k,kr,c,s)
        tl.store(K+dest,rk)
        tl.store(V+dest,val)
        if a>0:
            # The ancestor can still revise this branch up to three
            # ticks later. Keep its private value even when j-1 is
            # published to all suffix readers at the next tick.
            ix=((bh*(W-1)+a-1)*4+j%4)*128+d
            tl.store(SK+ix,rk,mask=j<31)
            tl.store(SV+ix,val,mask=j<31)
            tl.store(K+prev+a*4096,u,mask=(j>0)&(j<31))
            tl.store(V+prev+a*4096,v,mask=(j>0)&(j<31))
@triton.jit
def _promote(C,BACKUP,POS,LEVEL,WHICH,B:tl.constexpr,W:tl.constexpr):
    p=tl.program_id(0)
    b=p%B
    i=(p//B)%4
    a=tl.load(WHICH+b)
    if (a!=0)&(i<=tl.load(LEVEL+b)):
        j=tl.load(POS+b)
        v=tl.arange(0,2048)
        row=(((p*16+v//128)*W)*32+j)*128+v%128
        old=tl.load(C+row)
        idx=(((p*16+v//128)*(W-1)+a-1)*4+j%4)*128+v%128
        other=tl.load(BACKUP+idx)
        tl.store(C+row,other)
        tl.store(BACKUP+idx,old)
class Crew(Branch):
    # All siblings start on the same tick. The primary produces the
    # next position. A later pass may request an already-active sibling.
    def __init__(self,m,b,n,w=2,share=True):
        self.used=0
        Fast.__init__(self,m,b,n)
        self.w=w;self.part=Partials(b,n,w,share)
        def alloc(*sz):return torch.zeros(*sz,device='cuda',dtype=m.dtype)
        self.kv=alloc(2,24,4,b,16,n,128)
        self.hist=alloc(2,24,4,b,16,w,32,128)
        self.backup=alloc(2,24,4,b,16,w-1,4,128)
        self.proposals=torch.zeros((4,b,w),device='cuda',dtype=torch.long)
        self.h=alloc(3,b,w,2048)
        self.swaps=torch.zeros_like(self.done)
        self.force_second=torch.full_like(self.done,-1)
        self.first_swap=torch.zeros_like(self.done)
        self.lanes=torch.arange(w,device='cuda')
        self.p.fill_(-1);self.p[0].zero_()
    def reset(self,x,force):
        Fast.reset(self,x,force)
        self.swaps.zero_();self.first_swap.zero_()
        self.proposals.copy_(self.tokens[...,None])
    def linear(self,x,w):
        if self.b*self.w<=4:return F.linear(x,w)
        return torch.cat([F.linear(v,w) for v in x.chunk(self.w,0)])
    def tick(self):
        p=self.p;b=self.b;w=self.w;tok=self.proposals
        m=self.m;good=p>=0;loc=torch.where(good,p,31)
        self.part.lengths(torch.where(good,loc+1,0))
        x=torch.cat([m.model.embed_tokens(tok[:1]),self.h])
        q=torch.empty((4,b,16,w,128),device='cuda',dtype=m.dtype)
        for j,l in enumerate(m.model.layers):
            qkv,gu=self.ws[j]
            u=self.linear(self.norm(l.input_layernorm,x),qkv)
            k,v=self.hist[:,j].unbind(0)
            _append[(4*b*16,)](u,loc,self.cos,self.sin,q,k,v,self.backup[0,j],self.backup[1,j],w,num_warps=1)
            y=self.part(q,self.kv[0,j],self.kv[1,j],k,v)
            if not self.part.layout:y=y.transpose(2,3)
            y=y.reshape(4,b,w,2048)
            x=x+self.norm(l.input_layernorm_2,self.linear(y,l.self_attn.o_proj.weight))
            g,u=self.linear(self.norm(l.post_attention_layernorm,x),gu).chunk(2,-1)
            x=x+self.norm(l.post_attention_layernorm_2,self.linear(F.silu(g)*u,l.mlp.down_proj.weight))
        h=self.norm(m.model.norm,x)
        return self.advance(h,p,tok,loc,good)
    def advance(self,h,p,tok,loc,good):
        m=self.m;w=self.w;b=self.b
        logits=self.linear(h,m.lm_head.weight)
        draft=logits.argmax(-1)
        dest=loc[3]+1
        self.ids[self.r,dest]=draft[3,:,0];self.log[self.r,dest]=logits[3,:,0]
        self.done.add_(good[3])
        forced=self.teach[self.r,loc+1]
        draft=torch.where(forced[...,None]>=0,forced[...,None],draft)
        draft[1,:,0].copy_(torch.where((p[1]==0)&(self.force_second>=0),self.force_second,draft[1,:,0]))
        same=((p[:,None]+1==p[None])&(draft[:,None,:,0]==tok[None,:,:,0])).any(1)
        pick=torch.where(good&~same,self.depth,-1).amax(0)
        sel=pick.clamp_min(0)
        j=p[sel,self.r]+1
        want=draft[sel,self.r,0]
        match=(good&(p==j)&(pick>=0))[...,None]&(tok==want[:,None])
        ix=torch.where(match,self.lanes,0).amax(-1)
        chosen,source=ix.max(0)
        promote=chosen>0
        level=torch.where(promote,source,sel)
        self.swaps.add_(promote)
        self.first_swap.add_(promote&(j==1))
        _promote[(2*24*4*b,)](self.hist,self.backup,j,level,chosen,b,w,num_warps=4)
        switch=promote&(self.depth[:3]==level)
        perm=torch.where(self.lanes==0,chosen[:,None],torch.where(self.lanes==chosen[:,None],0,self.lanes))
        perm=torch.where(switch[...,None],perm,self.lanes)
        self.h.copy_(h[:3].gather(2,perm[...,None].expand(-1,-1,-1,2048)))
        tok[1:].copy_(tok[:3].gather(2,perm))
        # The only row needing runner-up logits is the next frontier.
        row=logits[level,self.r,chosen]
        proposals=[draft[level,self.r,chosen]]
        for k in range(w-1):
            row.scatter_(1,proposals[-1][:,None],-torch.inf)
            proposals.append(row.argmax(1))
        columns=torch.stack(proposals,-1)
        wrong=torch.where(self.override>=0,self.override,(columns[:,0]+1)%49152)
        forced_cols=(wrong[:,None]+self.lanes)%49152
        forced_cols[:,1].copy_(torch.where(self.force_second>=0,self.force_second,forced_cols[:,1]))
        tok[0].copy_(torch.where(self.recover,forced_cols,columns))
        self.recover.zero_()
        nxt=j+promote.long()
        p[1:].copy_(torch.where(self.depth[:3]>=level,p[:3],-1))
        p[0].copy_(torch.where((pick>=0)&(nxt<31),nxt,-1))
        return self.done.min()

