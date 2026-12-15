"""Prefix-conditioned kernel ridge on a natural SPD Gram operator only."""
import torch
from tracebank import bank,now,qstats
from policy import check

def transpose_pair(x):return x.transpose(-2,-1)
def kernel(x,y):
    return (torch.nn.functional.normalize(x,dim=-1)@transpose_pair(torch.nn.functional.normalize(y,dim=-1))).square()

def augment(A):
    # Recycle a block subspace from the last two KNOWN prompt RHS, before
    # decoding starts. No future generated token is used to form Z.
    v=A[:,:,-2:]
    blocks=[v]
    for _ in range(3):blocks.append(A@blocks[-1])
    q=torch.linalg.qr(torch.cat(blocks,2),mode='reduced').Q
    t=torch.linalg.cholesky(q.mT@A@q)
    Z=torch.linalg.solve_triangular(t,q.mT,upper=False).mT
    return Z

def pcg(A,B,M=None,Z=None,cap=12):
    # All RHS columns are independent simulations, never an online batch.
    norm=lambda x:(x*x).sum(1,keepdim=True)
    dot=lambda a,b:(a*b).sum(1,keepdim=True)
    base=norm(B).clamp_min(1.e-30).sqrt()
    if Z is not None:
        AZ=A@Z
        x=Z@(Z.mT@B)
    else:x=torch.zeros_like(B)
    def project(r):
        z=M@r if M is not None else r
        return z-Z@(AZ.mT@z) if Z is not None else z
    r=B-A@x
    z=project(r)
    p=z
    rz=dot(r,z)
    residuals=[];snap=None
    for j in range(cap):
        ap=A@p
        alpha=rz/dot(p,ap).clamp_min(1.e-30)
        x=x+p*alpha
        r=r-ap*alpha
        z=project(r)
        nxt=dot(r,z)
        p=z+p*(nxt/rz.clamp_min(1.e-30))
        rz=nxt
        residuals.append(norm(r).sqrt()/base)
        if j==3:snap=x
    rr=torch.stack(residuals,dim=-1)
    first=torch.where(rr<1.e-4,torch.arange(1,cap+1,device=rr.device),cap+1).amin(-1)
    return snap,dict(after4=qstats(rr[...,3]),after12=qstats(rr[...,-1]),
                     iterations_capped=qstats(first),failed=int((first>cap).sum()))

def experiment(m,h,X,job):
    n=len(X)
    d=X.size(1)
    history=X[:,:,:3].double().transpose(1,2).reshape(-1,d,2048)
    change=X[:,:,3:].double()-X[:,:,:3].double()
    change=change.transpose(1,2).reshape(-1,d,2048)
    live=h[:,:,:3].transpose(1,2).reshape(-1,32,2048).double()
    start=now()
    K=kernel(history,history)
    I=torch.eye(d,device=K.device,dtype=K.dtype)
    A=(K+K.mT)*.5+job['ridge']*I
    E=torch.linalg.eigvalsh(A)
    assert float(E.amin())>0 and (A-A.mT).abs().amax()<1.e-10
    B=kernel(history,live)
    stats=dict(spectrum=[float(E.amin()),float(E.amax())],condition=qstats(E[:,-1]/E[:,0]),gram_diagnostics_ms=now()-start)
    t=now()
    L=torch.linalg.cholesky(A)
    sol=torch.cholesky_solve(B,L)
    stats.update(direct_ms=now()-t,relative_residual=float((A@sol-B).norm()/B.norm()))
    t=now()
    C=K[:,:,::8]
    small=C[:,::8]+1.e-6*I[:C.size(-1),:C.size(-1)]
    pre=C@torch.linalg.solve(small,C.mT)
    M=torch.cholesky_inverse(torch.linalg.cholesky((pre+pre.mT)*.5+job['ridge']*I))
    Z=augment(A)
    stats.update(recycle_precondition_ms=now()-t,orthogonality=float((Z.mT@A@Z-I[:8,:8]).abs().max()))
    coeff=dict(direct=sol,vote=B/B.sum(1,keepdim=True).clamp_min(1.e-20),
        nearest=torch.zeros_like(B).scatter(1,B.argmax(1,keepdim=True),1.))
    for k,matrix,basis in [('cold',None,None),('nystrom',M,None),('recycled',M,Z)]:
        t=now()
        coeff[k],stats[k]=pcg(A,B,matrix,basis)
        stats[k]['diagnostic_ms']=now()-t
        stats[k]['update_error']=qstats(((coeff[k]-sol).mT@change).norm(dim=-1)/(sol.mT@change).norm(dim=-1).clamp_min(1.e-20))
    guesses={}
    for k,a in coeff.items():
        proposal=live+job['scale']*(a.mT@change)
        y=torch.cat([m.lm_head(q).argmax(-1) for q in proposal.bfloat16().view(-1,2048).split(256)])
        guesses[k]=y.view(n,3,32).transpose(1,2)
    return stats,guesses

def evaluate(m,tok,job,out,step):
    data=bank(job,'validation')
    step()
    rows=[]
    for (b,c),val in data.items():
        contexts=[]
        for ids in val['input'][:,:c].split(b):
            _,h,_=m.model(input_ids=ids.contiguous(),use_cache=False)
            contexts.append(torch.stack([x[:,-job['landmarks']:] for x in h],2))
            del h,_
            step()
        X=torch.cat(contexts)
        stats,guesses=experiment(m,val['hidden'],X,job)
        checks={k:check(val,v,b) for k,v in guesses.items()}
        rows.append(dict(b=b,c=c,stats=stats,checks=checks))
        print('PREFIX',b,c,'wave change',{k:sum(r['waves_delta']) for k,r in checks.items()},
              'median res4',{k:stats[k]['after4']['median'] for k in ('cold','nystrom','recycled')})
        step()
    metrics={k+'_extra':sum(sum(x['checks'][k]['waves_delta']) for x in rows) for k in rows[0]['checks']}
    return dict(cases=rows,metrics=metrics,
       caveat='The 64 final prefix outputs require the last attention and MLP missing from incumbent prefill. This rejection screen grants them free. Diagnostic GPU times are multi-RHS, include diagnostics and cannot be read as decode gains. A solver is only part of the optional kernel extrapolator. CG acts on the regularized PSD kernel, never on a loop Jacobian.')
