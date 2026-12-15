from diagpanel import *
# The prompt has already finished. Compare the same 16 native queries against
# the uncompressed and latent banks and score a single union of private rows.
@triton.jit
def _impact(K0,K1,K2,K3,V0,V1,V2,V3,W,F,Q,M,D,S,N:tl.constexpr,B:tl.constexpr,FAST:tl.constexpr):
    bh=tl.program_id(0)
    h=bh%16
    t=tl.program_id(1)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    row=tl.arange(0,16)
    idx=((bh//16*N+t[:,None])*16+h)*128+d[None,:]
    ks=(K0,K1,K2,K3)
    vs=(V0,V1,V2,V3)
    k=tl.full((B,128),0.,tl.float32)
    v=tl.full((B,128),0.,tl.float32)
    for i in tl.static_range(4):
        k+=tl.load(ks[i]+idx).to(tl.float32)*tl.load(W+(h*4+i)*128+d)
        v+=tl.load(vs[i]+idx).to(tl.float32)*tl.load(W+(64+h*4+i)*128+d)
    k=k.to(tl.bfloat16)
    v=v.to(tl.bfloat16).to(tl.float32)
    invalid=(t<8)|(t>=N-56)
    score=tl.full((B,),0.,tl.float32)
    for i in tl.static_range(4):
        q=tl.load(Q+((bh*4+i)*16+row[:,None])*128+d[None,:])
        u=tl.load(F+(h*4+i)*128+d)
        qa=(q.to(tl.float32)*u).to(tl.bfloat16)
        raw=tl.load(ks[i]+idx)
        dv=tl.load(vs[i]+idx).to(tl.float32)-v*tl.load(F+(64+h*4+i)*128+d)
        value=tl.sum(dv*dv,1)*(100./128)
        a=tl.dot(q,tl.trans(raw))*0.08838834764831845
        b=tl.dot(qa,tl.trans(k))*0.08838834764831845
        if FAST:
            risk=tl.exp(tl.minimum(tl.maximum(a,b),60.))*tl.sqrt((a-b)*(a-b)+value[None,:])
            score=tl.maximum(score,tl.sum(risk,0))
        else:
            addr=(((bh*4+i)*32+row[:,None])*N+t[None,:])
            tl.store(M+addr,tl.where(invalid[None,:],-float('inf'),a))
            tl.store(M+addr+N*16,tl.where(invalid[None,:],-float('inf'),b))
            tl.store(D+(bh*4+i)*N+t,tl.sqrt(value))
    if FAST:tl.store(S+bh*N+t,tl.where(invalid,float('inf'),score))
@triton.jit
def _normscores(M,L,N:tl.constexpr):
    row=tl.program_id(0)
    t=tl.arange(0,N)
    x=tl.load(M+row*N+t)
    mu=tl.max(x,0)
    tl.store(L+row,mu+tl.log(tl.sum(tl.exp(x-mu),0)))
@triton.jit
def _rank(M,D,L,S,N:tl.constexpr,B:tl.constexpr,MASS:tl.constexpr):
    bh=tl.program_id(0)
    t=tl.program_id(1)*B+tl.arange(0,B)
    r=tl.arange(0,16)
    score=tl.full((B,),0.,tl.float32)
    for i in tl.static_range(4):
        j=(bh*4+i)*32+r
        a=tl.exp(tl.load(M+j[:,None]*N+t[None,:])-tl.load(L+j)[:,None])
        b=tl.exp(tl.load(M+(j[:,None]+16)*N+t[None,:])-tl.load(L+j+16)[:,None])
        v=tl.load(D+(bh*4+i)*N+t)
        s=a if MASS else .5*(a+b)*v[None,:]+tl.abs(a-b)
        score=tl.maximum(score,tl.sum(s,0))
    tl.store(S+bh*N+t,tl.where((t<8)|(t>=N-56),float('inf'),score))
class Local(Diagonal):
    def __init__(self,m,b,n,kind='pair',rule='bound',frac=.125):
        super().__init__(m,b,n,kind,frac)
        self.rule=rule
        self.rope=m.model.rotary_emb(self.h,torch.arange(n-16,n,device='cuda')[None])
        self.tmp=torch.empty((b*16*4*32,n),device='cuda') if rule!='fast' else torch.empty(1,device='cuda')
        self.scale=torch.empty(b*16*4*32,device='cuda')
        self.dv=torch.empty(b*16*4*n,device='cuda')
    def reset(self,x,force):
        self.ql=[]
        def getq(mod,inputs,y):
            self.ql.append(y[:,-16:].clone())
        hooks=[l.self_attn.q_proj.register_forward_hook(getq) for l in self.m.model.layers]
        try:super().reset(x,force)
        finally:
            for h in hooks:h.remove()
            self.ql=None;self.qpanel=None
    def pack(self,cache):
        q=torch.stack(self.ql).view(4,24,self.b,16,16,128).permute(1,2,4,0,3,5)
        c,s=self.rope
        self.qpanel=(q*c+torch.cat([-q[...,64:],q[...,:64]],-1)*s).contiguous()
        super().pack(cache)
    def score(self,k,v,j,score):
        n=self.n;bh=self.b*16
        _impact[(bh,n//32)](*k,*v,self.w[j],self.restore[j],self.qpanel[j],self.tmp,self.dv,score,n,32,self.rule=='fast',num_warps=4)
        if self.rule!='fast':
            _normscores[(bh*128,)](self.tmp,self.scale,n)
            _rank[(bh,n//64)](self.tmp,self.dv,self.scale,score,n,64,self.rule=='mass')

