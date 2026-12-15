"""Online squared-cosine ridge projection for verified drafts only."""
import torch, triton
import triton.language as tl
from fitted_prefix import Prefill
from torch.nn.functional import normalize

@triton.jit
def _sweep(A,O,N:tl.constexpr):
    # The SPD 64x64 matrix fits in one CTA. At pivot k, Gauss-Jordan
    # elimination in packed form gives M -= (M[:,k]-e_k)(M[k,:]+e_k)/M[k,k].
    # Prefix kernels have a strict ridge, so exact arithmetic needs no pivot.
    ix=tl.arange(0,N)
    slot=tl.program_id(0)*(N*N)+ix[:,None]*N+ix[None,:]
    x=tl.load(A+slot)
    for k in range(N):
        e=(ix==k).to(tl.float32)
        row=tl.sum(x*e[:,None],axis=0)
        col=tl.sum(x*e[None,:],axis=1)
        p=tl.sum(row*e,axis=0)
        x=x-((col-e)/p)[:,None]*(row+e)[None,:]
    tl.store(O+slot,x)

def inverse(A):
    A=A.contiguous()
    n=A.size(-1)
    z=torch.empty_like(A)
    _sweep[(len(A),)](A,z,n,num_warps=4 if n==64 else 1)
    return z

class KernelHead:
    def __init__(self,m,b,name):
        self.b=b
        self.method=name
        self.m=m
        self.depths=(0,1,2) if b==1 else (1,2)
        self.n=len(self.depths)*b
        z=lambda *dims:torch.zeros((self.n,64,*dims),device='cuda')
        self.X=z(2048)
        self.D=z(2048)
        self.I=torch.eye(64,device='cuda')
        self.M=z(64)
        self.A=z(64)

    def prefill(self,*args):
        return Prefill(*args,self)

    def fit(self,hs):
        H=torch.cat([hs[j] for j in self.depths],0)
        D=torch.cat([hs[3]-hs[j] for j in self.depths],0)
        self.X.copy_(normalize(H,dim=-1))
        if self.method=='vote':
            self.D.copy_(D)
            return
        K=(self.X@self.X.mT).square()
        A=(K+K.mT)*.5+.1*self.I
        self.A.copy_(A)
        if self.method=='direct':
            # Precontract once across 2048 output coordinates.
            self.D.copy_(inverse(A)@D)
        else:
            assert self.method=='nystrom'
            C=K[:,:,::8]
            small=C[:,::8]+1.e-6*self.I[:8,:8]
            # Invert the Nystrom approximation via Woodbury.
            T=C.mT@C+.1*small
            self.M.copy_(10.*(self.I-(C@inverse(T))@C.mT))
            self.D.copy_(D)

    def diagnostic(self):
        if self.method=='vote':return {}
        A=self.A
        sp=torch.linalg.eigvalsh(A.double())
        out=dict(min_eig=float(sp.amin()),max_eig=float(sp.amax()))
        assert out['min_eig']>.09
        if self.method=='direct':
            e=A.double()@inverse(A).double()-self.I.double()
            out['inv_residual']=float(e.abs().max())
            assert out['inv_residual']<1.e-3
        else:
            C=(A-.1*self.I)[:,:,::8].double()
            small=C[:,::8]+1.e-6*self.I[:8,:8]
            ideal=C@torch.linalg.solve(small,C.mT)+.1*self.I
            out['pre_residual']=float((ideal@self.M.double()-self.I).abs().max())
            assert out['pre_residual']<.01
        return out

    def __call__(self,x,depth):
        h=x.reshape(-1,1,2048).float()
        b=self.b
        def select(w):
            parts=[w[i*b:(i+1)*b] for i in [self.depths.index(j) for j in depth]]
            return parts[0] if len(parts)==1 else torch.cat(parts)
        rhs=(select(self.X)@normalize(h,dim=-1).mT).square()
        if self.method=='vote':
            v=rhs/rhs.sum(1,keepdim=True).clamp_min(1.e-20)
        elif self.method=='direct':
            v=rhs
        else:
            A=select(self.A)
            M=select(self.M)
            r=rhs
            v=torch.zeros_like(rhs)
            z=M@r
            p=z
            dot=lambda a,b:(a*b).sum(1,keepdim=True)
            rz=dot(r,z)
            for i in range(4):
                ap=A@p
                alpha=rz/dot(p,ap).clamp_min(1.e-20)
                v=v+p*alpha
                if i==3:break
                r=r-ap*alpha
                z=M@r
                nxt=dot(r,z)
                p=z+p*(nxt/rz.clamp_min(1.e-20))
                rz=nxt
        u=h+.5*(v.mT@select(self.D))
        return self.m.lm_head(u.bfloat16()).argmax(-1)

def build(m,b,c,k,job):
    assert job['landmarks']==64 and job['ridge']==.1 and job['scale']==.5
    return KernelHead(m,b,k),dict(landmarks=64,ridge=.1,scale=.5,solver=k)
