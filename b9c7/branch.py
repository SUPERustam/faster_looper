from sibling import *
import triton
import triton.language as tl
@triton.jit
def _round(z):
    return tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", constraints="=h,f",args=[z],dtype=tl.bfloat16,is_pure=True,pack=1)
@triton.jit
def _rot(x,r,c,s):
    return _round(_round(x*c).to(tl.float32)+_round(r*s).to(tl.float32))
@triton.jit
def _put(QKV,POS,COS,SIN,Q,K,V,W:tl.constexpr=2,N:tl.constexpr=0):
    bh=tl.program_id(0)
    d=tl.arange(0,128)
    flip=(d+64)%128
    h=bh%16
    p=bh//16
    j=tl.load(POS+p)
    c=tl.load(COS+j*128+d).to(tl.float32)
    s=tl.load(SIN+j*128+d).to(tl.float32)*tl.where(d<64,-1.,1.)
    for a in tl.static_range(W):
        t=(p*W+a)*6144+h*128
        q=tl.load(QKV+t+d).to(tl.float32)
        qr=tl.load(QKV+t+flip).to(tl.float32)
        k=tl.load(QKV+t+2048+d).to(tl.float32)
        kr=tl.load(QKV+t+2048+flip).to(tl.float32)
        v=tl.load(QKV+t+4096+d)
        tl.store(Q+(bh*W+a)*128+d,_rot(q,qr,c,s))
        if N==0:
            dest=((bh*W+a)*32+j)*128+d
        else:
            dest=((p*(N+32)+N+j)*16+h)*128+d
        tl.store(K+dest,_rot(k,kr,c,s))
        tl.store(V+dest,v)
@triton.jit
def _history(K,V,LOC,KT,VT):
    bh=tl.program_id(0)
    k=tl.program_id(1)
    j=tl.load(LOC+bh//16)
    d=tl.arange(0,1024)
    t=k*8+d//128
    a=bh*8192+1024*k+d
    # Alternative shares all earlier primary rows, differs only at j.
    u=tl.load(K+a)
    v=tl.load(V+a)
    tl.store(KT+a,u)
    tl.store(VT+a,v)
    u=tl.where(t==j,tl.load(K+a+4096),u)
    v=tl.where(t==j,tl.load(V+a+4096),v)
    tl.store(KT+a+4096,u)
    tl.store(VT+a+4096,v)
@triton.jit
def _exchange(C,POS,LEVEL,YES,B:tl.constexpr,L:tl.constexpr):
    p=tl.program_id(0)
    b=p%B
    i=(p//B)%4
    if (tl.load(YES+b)!=0)&(i<=tl.load(LEVEL+b)):
        j=tl.load(POS+b)
        a=tl.arange(0,2048)
        row=(((p*16+a//128)*2)*32+j)*128+a%128
        t=tl.load(C+row)
        r=tl.load(C+row+4096)
        tl.store(C+row,r)
        tl.store(C+row+4096,t)
class Branch(Fast):
    def __init__(self,m,b,n,share=True):
        self.used=0
        super().__init__(m,b,n)
        self.part=Partials(b,n,2,share)
        def alloc(*sz):return torch.zeros(*sz,device='cuda',dtype=m.dtype)
        self.kv=alloc(2,24,4,b,16,n,128)
        self.hist=alloc(2,24,4,b,16,2,32,128)
        self.buf=alloc(2,4,b,16,2,32,128)
        self.alt=torch.zeros_like(self.tokens)
        self.h=alloc(3,b,2,2048)
        self.swaps=torch.zeros_like(self.done)
        self.force_second=torch.full_like(self.done,-1)
        self.first_swap=torch.zeros_like(self.done)
        self.p.fill_(-1);self.p[0].zero_()
    def pack(self,c):
        for i,arr in enumerate([c.key_cache,c.value_cache]):
            for k,t in enumerate(arr):self.kv[i,k%24,k//24].copy_(t)
    def reset(self,x,force):
        super().reset(x,force)
        self.swaps.zero_();self.first_swap.zero_()
        self.alt.copy_(self.tokens)
    def linear(self,x,w):
        if self.b==1:return F.linear(x,w)
        return torch.cat([F.linear(v,w) for v in x.chunk(2,0)])
    def tick(self):
        p=self.p;b=self.b;tok=self.tokens;alt=self.alt
        m=self.m;good=p>=0;loc=torch.where(good,p,31)
        self.part.lengths(torch.where(good,loc+1,0))
        x=torch.cat([m.model.embed_tokens(torch.stack([tok[:1],alt[:1]],2)),self.h])
        kt,vt=self.buf.unbind(0)
        q=torch.empty((4,b,16,2,128),device='cuda',dtype=m.dtype)
        for j,l in enumerate(m.model.layers):
            qkv,gu=self.ws[j]
            u=self.linear(self.norm(l.input_layernorm,x),qkv)
            k,v=self.hist[:,j].unbind(0)
            _put[(4*b*16,)](u,loc,self.cos,self.sin,q,k,v,num_warps=1)
            _history[(4*b*16,4)](k,v,loc,kt,vt,num_warps=4)
            y=self.part(q,self.kv[0,j],self.kv[1,j],kt,vt).transpose(2,3).reshape(4,b,2,2048)
            x=x+self.norm(l.input_layernorm_2,self.linear(y,l.self_attn.o_proj.weight))
            g,u=self.linear(self.norm(l.post_attention_layernorm,x),gu).chunk(2,-1)
            x=x+self.norm(l.post_attention_layernorm_2,self.linear(F.silu(g)*u,l.mlp.down_proj.weight))
        h=self.norm(m.model.norm,x)
        logits=self.linear(h,m.lm_head.weight)
        draft=logits.argmax(-1)
        dest=loc[3]+1
        self.ids[self.r,dest]=draft[3,:,0];self.log[self.r,dest]=logits[3,:,0]
        self.done.add_(good[3])
        second=logits.scatter_(-1,draft.unsqueeze(-1),-torch.inf).argmax(-1)
        wrong=torch.where(self.override>=0,self.override,(draft[0,:,0]+1)%49152)
        draft[0,:,0].copy_(torch.where(self.recover,wrong,draft[0,:,0]))
        second[0,:,0].copy_(torch.where(self.recover,torch.where(self.force_second>=0,self.force_second,(wrong+1)%49152),second[0,:,0]))
        self.recover.zero_()
        forced=self.teach[self.r,loc+1]
        draft=torch.where(forced[...,None]>=0,forced[...,None],draft)
        # Fault injection is disabled in timed runs. A forced revision on the
        # second pass guarantees an actual sibling exchange in the test.
        draft[1,:,0].copy_(torch.where((p[1]==0)&(self.force_second>=0),self.force_second,draft[1,:,0]))
        # Oldest incorrect edge determines the replacement. If an already
        # evaluated sibling agrees, retain that whole position, then re-root.
        same=((p[:,None]+1==p[None])&(draft[:,None,:,0]==tok[None])).any(1)
        pick=torch.where(good&~same,self.depth,-1).amax(0)
        sel=pick.clamp_min(0)
        j=p[sel,self.r]+1
        want=draft[sel,self.r,0]
        match=good&(p==j)&(alt==want)
        promote=match.any(0)&(pick>=0)
        level=torch.where(promote,match.long().argmax(0),sel)
        self.swaps.add_(promote)
        self.first_swap.add_(promote&(j==1))
        _exchange[(2*24*4*b,)](self.hist,j,level,promote,b,24,num_warps=4)
        switch=promote&(self.depth[:3]==level)
        self.h.copy_(torch.where(switch[...,None,None],h[:3].flip(2),h[:3]))
        main=torch.where(switch,alt[:3],tok[:3])
        other=torch.where(switch,tok[:3],alt[:3])
        tok[1:].copy_(main);alt[1:].copy_(other)
        col=promote.long()
        tok[0].copy_(draft[level,self.r,col]);alt[0].copy_(second[level,self.r,col])
        nxt=j+col
        p[1:].copy_(torch.where(self.depth[:3]>=level,p[:3],-1))
        p[0].copy_(torch.where((pick>=0)&(nxt<31),nxt,-1))
        return self.done.min()
    def audit(self,ids,c,logs):
        mism=[]
        for i,arr in enumerate([c.key_cache,c.value_cache]):
            for k,t in enumerate(arr):
                pref=self.kv[i,k%24,k//24]
                new=self.hist[i,k%24,k//24,:,:,0,:31]
                mism.append((pref.view(torch.int16)!=t[:,:,:self.n].view(torch.int16)).sum()+(new.view(torch.int16)!=t[:,:,self.n:].view(torch.int16)).sum())
        dif=torch.stack(mism);ref=torch.stack(logs,1)
        return dict(ticks=self.ticks,promotions=self.swaps.tolist(),first_promotions=self.first_swap.tolist(),ids_bad=int((self.ids[:,:32].cpu()!=ids).sum()),logit_bad=int((self.log[:,:32].view(torch.int16)!=ref.view(torch.int16)).sum()),
                    maxerr=float((self.log[:,:32].float()-ref.float()).abs().max()),kv_bad=int(dif.sum()),first_kv=dif.nonzero().flatten().tolist()[:6])

class Wide(Branch):
    # Test if all 32 rows at b=4 retain native GEMM arithmetic.
    def linear(self,x,w):
        return F.linear(x,w)

class Solo(Fast):
    # Identical greedy pipeline with one branch, fused RoPE and KV append.
    def tick(self):
        p=self.p;b=self.b;tok=self.tokens;m=self.m
        good=p>=0;loc=torch.where(good,p,31)
        lens=torch.where(good,loc+self.n+1,1).flatten().int()
        x=torch.cat([m.model.embed_tokens(tok[:1]),self.h])
        q=torch.empty((4*b,1,16,128),device='cuda',dtype=m.dtype)
        for j,l in enumerate(m.model.layers):
            qkv,gu=self.ws[j]
            u=self.linear(self.norm(l.input_layernorm,x),qkv)
            k,v=self.kv[:,j].unbind(0)
            _put[(4*b*16,)](u,loc,self.cos,self.sin,q,k,v,1,self.n,num_warps=1)
            y=self.attention(j,q,k,v,lens)
            x=x+self.norm(l.input_layernorm_2,self.linear(y,l.self_attn.o_proj.weight))
            g,u=self.linear(self.norm(l.post_attention_layernorm,x),gu).chunk(2,-1)
            x=x+self.norm(l.post_attention_layernorm_2,self.linear(F.silu(g)*u,l.mlp.down_proj.weight))
        h=self.norm(m.model.norm,x)
        return self.advance(h,p,tok,loc,good)
