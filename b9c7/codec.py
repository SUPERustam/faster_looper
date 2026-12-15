from fast import *
import triton
import triton.language as tl
@triton.jit
def _score(
    K0,K1,K2,K3,V0,V1,V2,V3,W,Q,S,QBAR,LOGITS,
    N:tl.constexpr,B:tl.constexpr,OFF:tl.constexpr,STOP:tl.constexpr,GATED:tl.constexpr,
    FACTOR_FIRST:tl.constexpr,FACTOR_STOP:tl.constexpr,REUSE_LIVE:tl.constexpr,
):
    bh=tl.program_id(0)
    h=bh%16
    t=tl.program_id(1)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    idx=((bh//16*N+t[:,None])*16+h)*128+d[None,:]
    ks=(K0,K1,K2,K3)
    vs=(V0,V1,V2,V3)
    k=tl.full((B,128),0.,tl.float32)
    v=tl.full((B,128),0.,tl.float32)
    if REUSE_LIVE:
        live_keys=(tl.load(K1+idx).to(tl.float32),tl.load(K2+idx).to(tl.float32))
        live_values=(tl.load(V1+idx).to(tl.float32),tl.load(V2+idx).to(tl.float32))
    for i in tl.static_range(FACTOR_FIRST,FACTOR_STOP):
        if REUSE_LIVE:
            ki=live_keys[i-1]
            vi=live_values[i-1]
        else:
            ki=tl.load(ks[i]+idx).to(tl.float32)
            vi=tl.load(vs[i]+idx).to(tl.float32)
        k+=ki*tl.load(W+h*4+i)
        v+=vi*tl.load(W+64+h*4+i)
    k=k.to(tl.bfloat16).to(tl.float32)
    v=v.to(tl.bfloat16).to(tl.float32)
    if GATED:
        qbar=tl.load(QBAR+bh*128+d)
        logit=tl.sum(k*qbar[None,:],1)*0.08838834764831845
        if not REUSE_LIVE:tl.store(LOGITS+bh*N+t,logit)
    score=tl.full((B,),0.,tl.float32)
    for i in tl.static_range(OFF,STOP):
        if REUSE_LIVE:
            ki=live_keys[i-1]
            vi=live_values[i-1]
        else:
            ki=tl.load(ks[i]+idx).to(tl.float32)
            vi=tl.load(vs[i]+idx).to(tl.float32)
        dk=ki-k*tl.load(W+h*4+i)
        dv=vi-v*tl.load(W+64+h*4+i)
        rv=tl.load(Q+(h*4+i)*128+d)
        score=tl.maximum(score,tl.sum(dk*dk*rv[None,:]+dv*dv*(100./128),1))
    score=tl.where((t<8)|(t>=N-56),float('inf'),score)
    tl.store(S+bh*N+t,score)
    if GATED and REUSE_LIVE:tl.store(LOGITS+bh*N+t,logit)
@triton.jit
def _pack(
    X0,X1,X2,X3,W,IX,C,E,N:tl.constexpr,R:tl.constexpr,BS:tl.constexpr,B:tl.constexpr,
    FACTOR_FIRST:tl.constexpr,FACTOR_STOP:tl.constexpr,
):
    bh=tl.program_id(0)
    h=bh%16
    b=bh//16
    t=tl.program_id(1)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    pos=tl.load(IX+bh*N+t).to(tl.int32)
    idx=((b*N+pos[:,None])*16+h)*128+d[None,:]
    xs=(X0,X1,X2,X3)
    if tl.program_id(1)*B<R:
        for i in tl.static_range(FACTOR_FIRST,FACTOR_STOP):
            addr=(((i*BS+b)*(R+32)+t[:,None])*16+h)*128+d[None,:]
            tl.store(E+addr,tl.load(xs[i]+idx))
    else:
        z=tl.full((B,128),0.,tl.float32)
        for i in tl.static_range(FACTOR_FIRST,FACTOR_STOP):
            z+=tl.load(xs[i]+idx).to(tl.float32)*tl.load(W+h*4+i)
        tl.store(C+((b*(N-R)+t[:,None]-R)*16+h)*128+d[None,:],z)
@triton.jit
def _merge(Y,L,Z,M,W,O,B:tl.constexpr,START:tl.constexpr,COUNT:tl.constexpr):
    p=tl.program_id(0)
    d=tl.arange(0,128)
    h=p%16
    i=p//16//B
    b=p//16%B
    v=tl.load(Y+p*128+d).to(tl.float32)
    if COUNT==4 or ((i>=START)&(i<START+COUNT)):
        lane=i-START
        a=tl.load(L+p)
        c=tl.load(M+(b*16+h)*COUNT+lane)
        f=tl.sigmoid(c-a)
        z=tl.load(Z+((b*COUNT+lane)*16+h)*128+d).to(tl.float32)
        v=v+f*(z*tl.load(W+h*4+i)-v)
    tl.store(O+p*128+d,v)

class Panel(Fast):
    def __init__(self,m,b,n,kind='rank',frac=.125):
        self.used=64+round((n-64)*frac/16)*16
        super().__init__(m,b,n)
        t=torch.load(base/'fit/basis.pt',map_location='cuda',weights_only=True)
        self.w=t['w'].transpose(0,1).contiguous()
        self.late=kind.startswith('late')
        if self.late:
            # Work in the three-pass subspace while leaving the first intact
            w=torch.linalg.eigh(t['g'][:,:, :,1:,1:].cpu())[1][...,-1].float()
            w=(w*w.sum(-1,keepdim=True).sign())
            self.w.zero_()
            self.w[...,1:]=w.transpose(0,1).cuda()
            if kind=='late_mean':self.w[...,1:]=3**(-.5)
            self.first=torch.zeros(2,24,b,n+32,16,128,device='cuda',dtype=m.dtype)
        if kind=='mean':self.w.fill_(.5)
        self.q2=t['q2'].contiguous()
        self.c=torch.zeros(2,24,b,n-self.used,16,128,device='cuda',dtype=m.dtype)
        self.qw=self.w[:,0].transpose(1,2).contiguous()[:,None,:,:,None]
        self.kind=kind
    def pack(self,cache):
        n=self.n;b=self.b;R=self.used
        score=torch.empty((b,16,n),device='cuda',dtype=torch.float32)
        query=getattr(self,'common_query',None)
        gated=query is not None
        logits=torch.empty_like(score) if gated else score
        score_stop=getattr(self,'score_stop',4)
        live_only=getattr(self,'pack_live_only',False)
        if live_only:
            assert self.late and score_stop==3 and self.commit_stage==2
            factor_first,factor_stop=1,3
        else:
            factor_first,factor_stop=0,4
        reuse_score_loads=getattr(self,'reuse_score_loads',False)
        assert not reuse_score_loads or live_only
        capture_indices=getattr(self,'capture_pack_indices',False)
        if capture_indices:
            self.pack_indices=[]
        for j in range(24):
            k=cache.key_cache[j::24];v=cache.value_cache[j::24]
            assert all(x.stride(1)==128 and x.stride(2)==2048 for x in k+v)
            qbar=query[j] if gated else score
            _score[(b*16,n//8)](*k,*v,self.w[j],self.q2[j],score,qbar,logits,n,8,int(self.late),score_stop,gated,factor_first,factor_stop,reuse_score_loads)
            if gated:
                centered=logits-logits[...,8:-56].mean(dim=-1,keepdim=True)
                score.mul_((2*centered).clamp(-math.log(2),math.log(2)).exp())
            ix=torch.argsort(score,dim=-1,descending=True)
            if capture_indices:self.pack_indices.append(ix)
            for i,arr in enumerate([k,v]):
                if self.late:self.first[i,j,:,:n].copy_(arr[0].transpose(1,2))
                _pack[(b*16,n//16)](*arr,self.w[j,i],ix,self.c[i,j],self.kv[i,j],n,R,b,16,factor_first,factor_stop)
    def attention(self,j,q,K,V,lens):
        b=self.b
        y,l=flash_attn_with_kvcache(q,K.flatten(0,1),V.flatten(0,1),cache_seqlens=lens,return_softmax_lse=True)
        layout=getattr(self,'common_query_layout','four')
        start=0 if layout=='four' else 1
        stop=4 if layout=='four' else 3
        count=stop-start
        stages=q.view(4,b,16,128).transpose(0,1)
        qs=(stages[:,start:stop]*self.qw[j,:,start:stop]).to(q.dtype)
        if layout=='grouped':
            # FlashAttention assigns consecutive query heads to the same KV head.
            qs=qs.transpose(1,2).reshape(b,1,16*count,128)
        else:
            qs=qs.contiguous()
        shared_lens=self.shared_lens if self.guard_idle_shared else None
        z,m=flash_attn_with_kvcache(
            qs,self.c[0,j],self.c[1,j],cache_seqlens=shared_lens,return_softmax_lse=True,
        )
        if layout=='grouped':
            z=z.reshape(b,16,count,128).transpose(1,2).contiguous()
            m=m.reshape(b,16,count).contiguous()
        o=torch.empty_like(y)
        _merge[(b*64,)](y,l,z,m,self.w[j,1],o,b,start,count)
        if self.late:
            first=self.first[:,j]
            o[:b].copy_(flash_attn_with_kvcache(q[:b],first[0],first[1],cache_seqlens=self.l0,num_splits=self.sp))
        return o.view(4,b,2048)
