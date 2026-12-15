"""An interpolative decomposition of draft logit error in known coordinates."""
import torch,scipy.linalg,hashlib
import triton
import triton.language as tl
from tracebank import rsvd_right,flat,bank,now,qstats
from rounding import micro,int8,encode
from policy import check

def nibble(W):
    a=W.float().reshape(len(W),16,128)
    s=(a.abs().amax(-1)/7).clamp_min(2.**-20).half()
    val=(a/s.float()[:,:,None]).round().clamp(-7,7).to(torch.int8)
    d=(val.float()*s.float()[:,:,None]).flatten(1)
    v=(val+8).byte()
    q=(v[:,:,:64]|(v[:,:,64:]<<4)).flatten(1)
    return q.contiguous(),s.T.contiguous(),d

@triton.jit
def _nibble(X,Q,S,Y,B:tl.constexpr,N:tl.constexpr,BN:tl.constexpr):
    rows=tl.arange(0,16)
    cols=tl.program_id(0)*BN+tl.arange(0,BN)
    idx=tl.arange(0,64)
    acc=tl.full((16,BN),0.,tl.float32)
    for k in range(16):
        lo=tl.load(X+rows[:,None]*2048+128*k+idx[None,:],rows[:,None]<B,0.)
        hi=tl.load(X+rows[:,None]*2048+128*k+64+idx[None,:],rows[:,None]<B,0.)
        q=tl.load(Q+cols[:,None]*1024+k*64+idx[None,:])
        scale=tl.load(S+k*N+cols).to(tl.float32)
        a=(q&15).to(tl.int8)-8
        b=(q>>4).to(tl.int8)-8
        cur=tl.dot(lo,tl.trans(a.to(tl.bfloat16)))
        cur=tl.dot(hi,tl.trans(b.to(tl.bfloat16)),cur)
        acc+=cur*scale[None,:]
    tl.store(Y+rows[:,None]*N+cols[None,:],acc,rows[:,None]<B)

def int4(x,q,s,layout):
    n=len(q)
    b=x.numel()//2048
    bn,warps,stages=layout
    assert b<=16 and x.is_contiguous()
    z=torch.empty((*x.shape[:-1],n),device='cuda',dtype=torch.float32)
    _nibble[(n//bn,)](x,q,s,z,b,n,bn,num_warps=warps,num_stages=stages)
    return z

def compensate(Y,X,C):
    if C is None:return Y
    coef,features=C
    x=X.index_select(-1,features) if features.ndim==1 else X@features
    return Y+(x@coef.T).float()

def fit(W,H,r,subset):
    q,s,d=nibble(W)
    E=W.double()-d.double()
    T=H.double()
    P,sig=rsvd_right(T,r)
    diag=dict(singular=sig.tolist())
    _,_,piv=scipy.linalg.qr(P[:,:subset].T.contiguous().cpu().numpy(),mode='economic',pivoting=True)
    ids=torch.tensor(piv[:r].copy(),device=W.device,dtype=torch.long)
    top=T.square().sum(0).topk(r).indices
    def make(B,J):
        return (B.bfloat16().contiguous(),J.contiguous())
    out=dict(plain=None,pca=make(E@P,P.bfloat16()))
    for name,J in [('energy',top),('qr',ids)]:
        X=T[:,J]
        G=X.T@X
        ridge=1.e-4*G.diagonal().mean()
        A=G+ridge*torch.eye(r,device=W.device,dtype=G.dtype)
        right=X.T@T
        F=torch.cholesky_solve(right,torch.linalg.cholesky(A))
        err=(X@F-T).norm()/T.norm()
        diag[name]=dict(cond=float(torch.linalg.cond(A)),residual=float(err),selected=J.tolist(),
            coeff_max=float(F.abs().amax()),solve_error=float((A@F-right).norm()/right.norm()))
        out[name+'_only']=make(E[:,J],J)
        out[name+'_id']=make(E@F.T,J)
    return q,s,d,out,diag

def evaluate(m,tok,job,out,step):
    data=bank(job['evaluation_source'],'validation')
    H=flat(bank(job,'train'),'hidden')[:,:3].reshape(-1,2048)
    W=m.lm_head.weight.contiguous()
    t=now()
    q,s,D,maps,diag=fit(W,H,job['rank'],job['basis'])
    ms=now()-t
    path=out/'interpolants.pt'
    torch.save(dict(q=q,s=s,maps=maps),path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    a,sc=encode(W)
    step()
    samples=[];results=[]
    for b in (1,2,3,4):
        x=H[:b].contiguous()
        target=x.float()@D.T
        base=micro(lambda:m.lm_head(x).argmax(-1))
        nearest=micro(lambda:int8(x,a,sc,(64,128,4,3)).argmax(-1))
        timings=[]
        for layout in job['layouts']:
            raw=int4(x,q,s,layout)
            err=(raw-target).abs().amax().item()
            assert err<.1,err
            timing=micro(lambda:int4(x,q,s,layout).bfloat16().argmax(-1))
            timings.append(dict(layout=layout,error=err,**timing))
        best=min(timings,key=lambda z:z['median_us'])
        cost={}
        for name,C in maps.items():
            cost[name]=micro(lambda:compensate(int4(x,q,s,best['layout']),x,C).bfloat16().argmax(-1))
        print('PRICE',b,base['median_us'],nearest['median_us'],best['median_us'],best['layout'],cost['qr_id']['median_us'])
        samples.append(dict(b=b,base=base,int8=nearest,tiles=timings,best=best,cost=cost))
        step()
    for (b,c),v in data.items():
        X=v['hidden'][:,:,:3].reshape(-1,2048).contiguous()
        for name,C in maps.items():
            vals=[];errs=[]
            for x in X.split(256):
                score=compensate(x.float()@D.T,x,C)
                exact=x.float()@W.float().T
                errs.append((score-exact).norm(dim=1)/exact.norm(dim=1))
                vals.append(score.bfloat16().argmax(1))
            y=torch.cat(vals).reshape(-1,32,3)
            row=check(v,y,b)
            row.update(b=b,c=c,method=name,rel=qstats(torch.cat(errs)))
            results.append(row)
        print('DRAFT',b,c,{z['method']:sum(z['waves_delta']) for z in results if (z['b'],z['c'])==(b,c)})
        step()
    totals={k+'_extra':sum(sum(r['waves_delta']) for r in results if r['method']==k) for k in maps}
    return dict(cases=results,components=samples,setup_ms=ms,diagnostics=diag,sha256=digest,metrics=dict(totals,
        saved_vs_nearest=sum(z['int8']['median_us']-z['cost']['qr_id']['median_us'] for z in samples)/4),
        scope='Numerical screen using FP32 reconstructed products and BF16 compensators on held-out traces. Kernel microseconds are separate. Direct column overwrite and ID use identical matrix sizes. No claim for emitted tokens from this oracle.')
