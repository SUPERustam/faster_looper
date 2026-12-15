from localpanel import *
from localpanel import _normscores,_rank
import re
@triton.jit
def _encode(X0,X1,X2,X3,E,B,Z,N:tl.constexpr,W:tl.constexpr,M:tl.constexpr,R:tl.constexpr):
    bh=tl.program_id(0)
    h=bh%16
    t=tl.program_id(1)*M+tl.arange(0,M)
    z=tl.program_id(2)*R+tl.arange(0,R)
    d=tl.arange(0,128)
    row=((bh//16*N+t[:,None])*16+h)*128+d[None,:]
    u=tl.full([M,R],0.,tl.float32)
    xs=(X0,X1,X2,X3)
    for i in tl.static_range(4):
        x=tl.load(xs[i]+row)
        r=tl.load(E+((h*512+128*i+d[:,None])*W+z[None,:]),mask=z[None,:]<W,other=0.)
        u=tl.dot(x,r,u)
    u-=tl.load(B+h*W+z,mask=z<W,other=0.)
    tl.store(Z+(bh*N+t[:,None])*W+z[None,:],u,mask=z[None,:]<W)

@triton.jit
def _jointimpact(K0,K1,K2,K3,V0,V1,V2,V3,A,B,UK,UV,MU,Q,S,D,N:tl.constexpr,W:tl.constexpr,R:tl.constexpr,BT:tl.constexpr):
    bh=tl.program_id(0)
    h=bh%16
    t=tl.program_id(1)*BT+tl.arange(0,BT)
    i=tl.program_id(2)
    d=tl.arange(0,128)
    r=tl.arange(0,R)
    s=tl.arange(0,16)
    u=((bh//16*N+t[:,None])*16+h)*128+d[None,:]
    if i==0:
        k=tl.load(K0+u)
        v=tl.load(V0+u)
    elif i==1:
        k=tl.load(K1+u)
        v=tl.load(V1+u)
    elif i==2:
        k=tl.load(K2+u)
        v=tl.load(V2+u)
    else:
        k=tl.load(K3+u)
        v=tl.load(V3+u)
    a=tl.load(A+(bh*N+t[:,None])*W+r[None,:],mask=r[None,:]<W,other=0.)
    b=tl.load(B+(bh*N+t[:,None])*W+r[None,:],mask=r[None,:]<W,other=0.)
    key=tl.load(UK+(((h*4+i)*128+d[:,None])*W+r[None,:]),mask=r[None,:]<W,other=0.)
    val=tl.load(UV+(((h*4+i)*128+d[:,None])*W+r[None,:]),mask=r[None,:]<W,other=0.)
    mean=tl.load(MU+(h*4+i)*128+d)
    q=tl.load(Q+((bh*4+i)*16+s[:,None])*128+d[None,:])
    # Key means are constant across the candidate rows and cancel in this softmax.
    qr=tl.dot(q,key).to(tl.bfloat16)
    actual=tl.dot(q,tl.trans(k))*0.08838834764831845
    approx=tl.dot(qr,tl.trans(a))*0.08838834764831845
    delta=v.to(tl.float32)-mean[None,:]-tl.dot(b,tl.trans(val))
    norm=tl.sqrt(tl.sum(delta*delta,1)*0.78125)
    valid=(t>=8)&(t<N-56)
    addr=(((bh*4+i)*32+s[:,None])*N+t[None,:])
    tl.store(S+addr,tl.where(valid[None,:],actual,-float('inf')))
    tl.store(S+addr+N*16,tl.where(valid[None,:],approx,-float('inf')))
    tl.store(D+(bh*4+i)*N+t,norm)

@triton.jit
def _gather(X0,X1,X2,X3,Z,IX,L,C,N:tl.constexpr,W:tl.constexpr,R:tl.constexpr,EX:tl.constexpr,B:tl.constexpr):
    bh=tl.program_id(0)
    t=tl.program_id(1)*16+tl.arange(0,16)
    pos=tl.load(IX+bh*N+t).to(tl.int32)
    h=bh%16
    b=bh//16
    if tl.program_id(1)*16<EX:
        d=tl.arange(0,128)
        src=((b*N+pos[:,None])*16+h)*128+d[None,:]
        xs=(X0,X1,X2,X3)
        for i in tl.static_range(4):
            addr=(((i*B+b)*(EX+32)+t[:,None])*16+h)*128+d[None,:]
            tl.store(C+addr,tl.load(xs[i]+src))
    else:
        r=tl.arange(0,R)
        val=tl.load(Z+(bh*N+pos[:,None])*W+r[None,:],mask=r[None,:]<W,other=0.)
        out_addr=(((b*(N-EX)+t[:,None]-EX)*16+h)*W+r[None,:])
        tl.store(L+out_addr,val,mask=r[None,:]<W)

@triton.jit
def _latentq(Q,UK,MEAN,Y,M,B:tl.constexpr,W:tl.constexpr,R:tl.constexpr,REP:tl.constexpr):
    p=tl.program_id(0)
    h=p%16
    i=p//16//B
    b=p//16%B
    d=tl.arange(0,128)
    r=tl.arange(0,R)
    z=tl.load(Q+p*128+d).to(tl.float32)
    base=(h*4+i)*128
    u=tl.load(UK+(base+d[:,None])*W+r[None,:],mask=r[None,:]<W,other=0.).to(tl.float32)
    mu=tl.load(MEAN+base+d)
    dest=p if REP else (b*4+i)*16+h
    tl.store(Y+dest*W+r,tl.sum(u*z[:,None],0),mask=r<W)
    tl.store(M+p,tl.sum(z*mu,0)*0.08838834764831845)
@triton.jit
def _latentmerge(Y,L,Z,M,BIAS,UV,MEAN,O,B:tl.constexpr,W:tl.constexpr,R:tl.constexpr,REP:tl.constexpr):
    p=tl.program_id(0)
    h=p%16
    i=p//16//B
    b=p//16%B
    d=tl.arange(0,128)
    r=tl.arange(0,R)
    a=tl.load(L+p)
    c=tl.load(M+(p if REP else (b*16+h)*4+i))+tl.load(BIAS+p)
    t=tl.sigmoid(c-a)
    v=tl.load(Y+p*128+d).to(tl.float32)
    src=p if REP else (b*4+i)*16+h
    z=tl.load(Z+src*W+r,mask=r<W,other=0.).to(tl.float32)
    base=(h*4+i)*128
    u=tl.load(UV+(base+d[:,None])*W+r[None,:],mask=r[None,:]<W,other=0.).to(tl.float32)
    val=tl.sum(u*z[None,:],1)+tl.load(MEAN+base+d)
    tl.store(O+p*128+d,v+t*(val-v))
def priced(n,width):
    # All four latent projections and means, including inactive lanes.
    T=n-64;A=585;U=207;D=128
    c=round(T*.125/16)*16
    budget=4*D*(U*(T-c)+A*c)+8*D*4*U
    setup=4*D*(width+2)*4*U
    credit=budget-setup-4*width*U*T
    if credit<0:raise ValueError((n,width,'infeasible'))
    return 64+int(credit//(4*D*A-4*width*U)//16)*16
class Joint(Local):
    def __init__(self,m,b,n,mode):
        s,p=map(int,re.findall('[0-9]+',mode))
        self.repeat=mode.startswith('duplicatejoint')
        self.wide=W=s+4*p;self.P=triton.next_power_of_2(W)
        self.used=priced(n,W)
        self.split_code=splits(b,(n-self.used)//(2 if W<=64 else 1))
        Fast.__init__(self,m,b,n)
        fac=torch.load(base/'jointfit'/f'f{s}p{p}.pt',map_location='cuda',weights_only=True)
        self.encode,self.restore,self.bias,self.mu=(fac[k] for k in ['encode','restore','bias','mean'])
        self.c=torch.zeros(2,24,b,n-self.used,16,W,device='cuda',dtype=m.dtype)
        self.indices=torch.arange(b,dtype=torch.int32,device='cuda').repeat(4)
        self.rope=m.model.rotary_emb(self.h,torch.arange(n-16,n,device='cuda')[None])
        self.profile=None
    def mark(self,i):
        if self.profile is not None:self.profile[i].record()
    def pack(self,cache):
        b=self.b;W=self.wide;P=self.P;n=self.n;bh=b*16
        q=torch.stack(self.ql).view(4,24,b,16,16,128).permute(1,2,4,0,3,5)
        c,s=self.rope
        qp=(q*c+torch.cat([-q[...,64:],q[...,:64]],-1)*s).contiguous()
        zs=torch.empty((2,bh,n,W),device='cuda',dtype=q.dtype)
        tmp=torch.empty((bh*128,n),device='cuda')
        norm=torch.empty(bh*128,device='cuda')
        dv=torch.empty(bh*4*n,device='cuda')
        score=torch.empty((bh,n),device='cuda')
        self.mark(0)
        for j in range(24):
            k=cache.key_cache[j::24];v=cache.value_cache[j::24]
            assert all(x.stride(1)==128 and x.stride(2)==2048 for x in k+v)
            for a,x in enumerate([k,v]):
                _encode[(bh,n//64,1)](*x,self.encode[a,j],self.bias[a,j],zs[a],n,W,64,P,num_warps=4,num_stages=2)
            self.mark(4*j+1)
            _jointimpact[(bh,n//32,4)](*k,*v,zs[0],zs[1],self.restore[0,j],self.restore[1,j],self.mu[1,j],qp[j],tmp,dv,n,W,P,32,num_warps=4,num_stages=2)
            _normscores[(bh*128,)](tmp,norm,n)
            _rank[(bh,n//64)](tmp,dv,norm,score,n,64,False,num_warps=4)
            self.mark(4*j+2)
            ix=score.argsort(-1,descending=True)
            self.mark(4*j+3)
            for a,x in enumerate([k,v]):
                _gather[(bh,n//16)](*x,zs[a],ix,self.c[a,j],self.kv[a,j],n,W,P,self.used,b)
            self.mark(4*j+4)
    def attention(self,j,q,K,V,lens):
        b=self.b;W=self.wide;P=self.P
        y,l=flash_attn_with_kvcache(q,K.flatten(0,1),V.flatten(0,1),cache_seqlens=lens,return_softmax_lse=True)
        shape=(b*4,1) if self.repeat else (b,4)
        lo=torch.empty((*shape,16,W),device='cuda',dtype=q.dtype)
        bias=torch.empty((4*b*16,),device='cuda')
        _latentq[(b*64,)](q,self.restore[0,j],self.mu[0,j],lo,bias,b,W,P,self.repeat,num_warps=4)
        z,m=flash_attn_with_kvcache(lo,self.c[0,j],self.c[1,j],cache_batch_idx=self.indices if self.repeat else None,softmax_scale=128**-.5,num_splits=self.split_code,return_softmax_lse=True)
        o=torch.empty_like(y)
        _latentmerge[(b*64,)](y,l,z,m,bias,self.restore[1,j],self.mu[1,j],o,b,W,P,self.repeat,num_warps=4)
        return o.view(4,b,2048)
    def breakdown(self,x):
        self.profile=[torch.cuda.Event(enable_timing=True) for i in range(97)]
        self.reset(x,False);sync()
        t=self.profile
        self.profile=None
        return dict(zip(['encode','impact','sort','gather'],np.array([a.elapsed_time(b) for a,b in zip(t,t[1:])]).reshape(-1,4).sum(0)))
    def check(self):
        # Independent dense reconstruction on five layers and all heads. The projected
        # attention can differ from this FP32 reference through BF16 query/output rounding.
        b=self.b;E=self.used;W=self.wide
        q=torch.randn(4*b,1,16,128,device='cuda',dtype=torch.bfloat16)
        lens=torch.full((4*b,),E,device='cuda',dtype=torch.int32)
        errors=[];tot=[]
        for j in [0,5,11,17,23]:
            raw=self.attention(j,q,self.kv[0,j],self.kv[1,j],lens).view(4,b,16,128).float()
            def restore(i):
                side=self.kv[i,j,:,:,:E].transpose(2,3).float()
                latent=self.c[i,j].transpose(1,2).float()
                mat=self.restore[i,j].view(16,4,128,W).permute(1,0,2,3).float()
                mean=self.mu[i,j].view(16,4,128).permute(1,0,2).float()
                full=latent[None]@mat[:,None].mT+mean[:,None,:,None]
                return torch.cat([side,full],3)
            a=(q.view(4,b,16,1,128).float()@restore(0).mT)*(128**-.5)
            val=(a.softmax(-1)@restore(1)).squeeze(3)
            errors.append((val-raw).square().sum());tot.append(val.square().sum())
        return float((sum(errors)/sum(tot)).sqrt())
