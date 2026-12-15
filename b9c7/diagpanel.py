from fast import *
import triton
import triton.language as tl
@triton.jit
def _score(K0,K1,K2,K3,V0,V1,V2,V3,W,F,Q,S,N:tl.constexpr,B:tl.constexpr,OFF:tl.constexpr):
    bh=tl.program_id(0)
    h=bh%16
    t=tl.program_id(1)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    idx=((bh//16*N+t[:,None])*16+h)*128+d[None,:]
    ks=(K0,K1,K2,K3)
    vs=(V0,V1,V2,V3)
    k=tl.full((B,128),0.,tl.float32)
    v=tl.full((B,128),0.,tl.float32)
    for i in tl.static_range(4):
        k+=tl.load(ks[i]+idx).to(tl.float32)*tl.load(W+(h*4+i)*128+d)
        v+=tl.load(vs[i]+idx).to(tl.float32)*tl.load(W+(64+h*4+i)*128+d)
    k=k.to(tl.bfloat16).to(tl.float32)
    v=v.to(tl.bfloat16).to(tl.float32)
    score=tl.full((B,),0.,tl.float32)
    for i in tl.static_range(OFF,4):
        dk=tl.load(ks[i]+idx).to(tl.float32)-k*tl.load(F+(h*4+i)*128+d)
        dv=tl.load(vs[i]+idx).to(tl.float32)-v*tl.load(F+(64+h*4+i)*128+d)
        rv=tl.load(Q+(h*4+i)*128+d)
        score=tl.maximum(score,tl.sum(dk*dk*rv[None,:]+dv*dv*(100./128),1))
    score=tl.where((t<8)|(t>=N-56),float('inf'),score)
    tl.store(S+bh*N+t,score)
@triton.jit
def _pack(X0,X1,X2,X3,W,IX,C,E,N:tl.constexpr,R:tl.constexpr,BS:tl.constexpr,B:tl.constexpr):
    bh=tl.program_id(0)
    h=bh%16
    b=bh//16
    t=tl.program_id(1)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    pos=tl.load(IX+bh*N+t).to(tl.int32)
    idx=((b*N+pos[:,None])*16+h)*128+d[None,:]
    xs=(X0,X1,X2,X3)
    if tl.program_id(1)*B<R:
        for i in tl.static_range(4):
            addr=(((i*BS+b)*(R+32)+t[:,None])*16+h)*128+d[None,:]
            tl.store(E+addr,tl.load(xs[i]+idx))
    else:
        z=tl.full((B,128),0.,tl.float32)
        for i in tl.static_range(4):
            z+=tl.load(xs[i]+idx).to(tl.float32)*tl.load(W+(h*4+i)*128+d)
        tl.store(C+((b*(N-R)+t[:,None]-R)*16+h)*128+d[None,:],z)
@triton.jit
def _merge(Y,L,Z,M,W,O,B:tl.constexpr):
    p=tl.program_id(0)
    d=tl.arange(0,128)
    h=p%16
    i=p//16//B
    b=p//16%B
    a=tl.load(L+p)
    c=tl.load(M+(b*16+h)*4+i)
    f=tl.sigmoid(c-a)
    v=tl.load(Y+p*128+d).to(tl.float32)
    z=tl.load(Z+((b*4+i)*16+h)*128+d).to(tl.float32)
    tl.store(O+p*128+d,v+f*(z*tl.load(W+(h*4+i)*128+d)-v))
@triton.jit
def _scale(Q,W,Z,B:tl.constexpr):
    p=tl.program_id(0)
    d=tl.arange(0,2048)
    i=p//B
    b=p%B
    x=tl.load(Q+p*2048+d).to(tl.float32)
    w=tl.load(W+i*2048+d)
    tl.store(Z+(b*4+i)*2048+d,x*w)
class Diagonal(Fast):
    def __init__(self,m,b,n,kind='rank',frac=.125):
        self.used=64+round((n-64)*frac/16)*16
        super().__init__(m,b,n)
        t=torch.load(base/'fit/basis.pt',map_location='cuda',weights_only=True)
        self.w=t['w'].transpose(0,1).contiguous()
        self.w=self.w[...,None].expand(-1,-1,-1,-1,128).contiguous()
        if kind=='pair':
            self.w=torch.load(base/'diagonal/full.pt',map_location='cuda',weights_only=True)['w'].contiguous()
        if kind=='mean':self.w.fill_(.5)
        if kind in ('anchor','last'):
            self.w.zero_();self.w[:,:,:,3].fill_(1)
            self.restore=torch.ones_like(self.w)
        else:self.restore=self.w
        self.q2=t['q2'].contiguous()
        self.c=torch.zeros(2,24,b,n-self.used,16,128,device='cuda',dtype=m.dtype)
        self.qw=self.restore[:,0].transpose(1,2).contiguous()[:,None,:,:,:]
        self.kind=kind
    def pack(self,cache):
        n=self.n;b=self.b;R=self.used
        score=torch.empty((b,16,n),device='cuda',dtype=torch.float32)
        for j in range(24):
            k=cache.key_cache[j::24];v=cache.value_cache[j::24]
            assert all(x.stride(1)==128 and x.stride(2)==2048 for x in k+v)
            if self.kind=='last':
                for i,arr in enumerate([k,v]):
                    self.c[i,j].copy_(arr[-1][:,:,:n-R].transpose(1,2))
                    for p in range(4):self.kv[i,j,p,:,:R].copy_(arr[p][:,:,n-R:].transpose(1,2))
                continue
            self.score(k,v,j,score)
            ix=torch.argsort(score,dim=-1,descending=True)
            for i,arr in enumerate([k,v]):
                if self.late:self.first[i,j,:,:n].copy_(arr[0].transpose(1,2))
                _pack[(b*16,n//16)](*arr,self.w[j,i],ix,self.c[i,j],self.kv[i,j],n,R,b,16)
    def attention(self,j,q,K,V,lens):
        b=self.b
        y,l=flash_attn_with_kvcache(q,K.flatten(0,1),V.flatten(0,1),cache_seqlens=lens,return_softmax_lse=True)
        qs=torch.empty((b,4,16,128),device=q.device,dtype=q.dtype)
        _scale[(4*b,)](q,self.qw[j],qs,b)
        z,m=flash_attn_with_kvcache(qs,self.c[0,j],self.c[1,j],return_softmax_lse=True)
        o=torch.empty_like(y)
        _merge[(b*64,)](y,l,z,m,self.restore[j,1],o,b)
        if self.late:
            first=self.first[:,j]
            o[:b].copy_(flash_attn_with_kvcache(q[:b],first[0],first[1],cache_seqlens=self.l0,num_splits=self.sp))
        return o.view(4,b,2048)
    def score(self,k,v,j,score):
        _score[(self.b*16,self.n//8)](*k,*v,self.w[j],self.restore[j],self.q2[j],score,self.n,8,int(self.late))
