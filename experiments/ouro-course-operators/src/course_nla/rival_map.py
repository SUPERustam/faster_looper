"""Closed-form reduced rank regression on depth changes.
Fit a metric from W differences between top competitors at the verified depth.
"""
import torch
from tracebank import bank,now,rsvd_right
from calibration import positions
from policy import check

def metric(h,W,decay):
    # The metric measures changes in the logit gaps, not just RMS state error.
    # Stabilize its nullspace by including a small isotropic component.
    B=torch.zeros(2048,2048,device='cuda',dtype=torch.double)
    for x in h.split(1024):
        z=torch.nn.functional.linear(x,W).float()
        score,idx=z.topk(2,dim=1)
        gap=(score[:,0]-score[:,1]).double().clamp_min(0)
        E=(W[idx[:,0]].double()-W[idx[:,1]].double())/(1+gap[:,None]).sqrt()
        B.addmm_(E.T,E)
    B/=B.diagonal().mean().clone()
    B.diagonal().add_(decay)
    return torch.linalg.cholesky(B)

def gram(h,depth,ridge):
    G=torch.zeros(2048,2048,device=h.device,dtype=torch.double)
    H=torch.zeros_like(G)
    for d in depth:
        for xx in h.split(4096):
            X=xx[:,d].double()
            D=xx[:,3].double()-X
            G.addmm_(X.T,X); H.addmm_(X.T,D)
    G/=len(h)*len(depth); H/=len(h)*len(depth)
    reg=ridge*G.diagonal().mean()
    G.diagonal().add_(reg)
    return G,H

def fit(G,H,C,r):
    L=torch.linalg.cholesky(G)
    A=torch.cholesky_solve(H,L)
    rel=((G@A-H).norm()/H.norm()).item()
    assert rel<1.e-8
    Z=torch.linalg.solve_triangular(L,H,upper=False)
    outputs={'full':A}
    info=dict(normal_relative=rel,ridge_condition=float(torch.linalg.cond(G,p=1)))
    for k,F in [('isotropic',None),('rivals',C)]:
        weighted=Z if F is None else Z@F
        V,s=rsvd_right(weighted,r,extra=24,power=3)
        low=(weighted@V)@V.T
        info[k+'_retained']=float(low.square().sum()/weighted.square().sum())
        if F is not None:
            low=torch.linalg.solve_triangular(F.T,low.T,upper=True).T
        outputs[k]=torch.linalg.solve_triangular(L.T,low,upper=True)
    return outputs,info

def contracted(W,A,scale):
    return (W.double()+scale*(W.double()@A.T)).bfloat16()

def predict(v,W):
    raw=v['hidden']
    q=raw[:,:,:3].reshape(-1,2048)
    return torch.cat([torch.nn.functional.linear(t,W).argmax(-1) for t in q.split(128)]).view(len(raw),32,3)

def evaluate(m,tok,job,out,step):
    tr,cal=positions(m,tok,job,out,step)
    val=bank(job,'validation')
    W=m.lm_head.weight
    start=now();C=metric(tr[:,3],W,job['floor'])
    cm=now()-start
    step()
    rows=[];diagnostics=[]
    for ds in ([0,1,2],[0],[1],[2]):
        start=now()
        G,H=gram(tr,ds,job['ridge'])
        mats,info=fit(G,H,C,job['rank'])
        info.update(depth=ds,ms=now()-start)
        diagnostics.append(info)
        step()
        for kind,A in mats.items():
            for scale in job['stepsizes']:
                start=now()
                head=contracted(W,A,scale)
                prep=now()-start
                for (b,c),v in val.items():
                    base=v['arg'][:,:,:3]
                    guesses=predict(v,head)
                    q=base.clone()
                    for d in ds:q[:,:,d]=guesses[:,:,d]
                    rec=check(v,q,b)
                    rec.update(depth=ds,scale=scale,method=kind,b=b,c=c,precontract_ms=prep)
                    rows.append(rec)
                print('MAP',ds,kind,scale,'extra waves',[sum(y['waves_delta']) for y in rows[-3:]])
            step()
    # The selected depth-only screens grant free coexistence with a dense
    # readout for other positions. They require a separate implementation.
    stats={}
    for kind in ('full','isotropic','rivals'):
        for ds,name in [([0,1,2],'shared'),([0],'first'),([1],'second'),([2],'third')]:
            scores=[sum(sum(v['waves_delta']) for v in rows if v['depth']==ds and v['scale']==scale and v['method']==kind)
                    for scale in job['stepsizes']]
            stats[name+'_'+kind]=min(scores)
    return dict(cases=rows,calibration=cal,metric_ms=cm,systems=diagnostics,metrics=stats,
        scope='Diagnostic extra waves. A shared precontracted head only replaces non-emitting waves. Depth-only tests grant zero cost for mixing head weights in the same sweep. No gradient updates or changes to the four-pass target.')
