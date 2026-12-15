"""Streaming orthogonal updates of a locally calibrated change-of-depth map."""
import torch
from tracebank import now,bank,flat,rsvd_right,qstats
from policy import check

def givens(state,bottom):
    # Orthogonal elimination on the augmented problem [R,Q^T D;x,d].
    # All augmented columns receive the same plane rotation.
    for j in range(state.size(1)):
        high=state[:,j].clone()
        rho=torch.hypot(high[:,j:j+1],bottom[:,j:j+1])
        c=high[:,j:j+1]/rho
        s=bottom[:,j:j+1]/rho
        state[:,j]=c*high+s*bottom
        bottom=c*bottom-s*high
    return state

def prediction(state,x):
    r=x.size(-1)
    w=torch.linalg.solve_triangular(state[:,:,:r].mT,x.mT,upper=False)
    return w.mT@state[:,:,r:]

def solve(X,D,lag,ridge):
    n,t,r=X.shape
    eye=ridge**.5*torch.eye(r,device=X.device,dtype=X.dtype).expand(n,-1,-1)
    zero=torch.zeros(n,r,D.size(-1),device=X.device,dtype=X.dtype)
    state=torch.cat((eye,zero),-1)
    stream=[];rebuilt=[];naive=[];closest=[]
    cues=[];base_times=[];times=[]
    for j in range(t):
        k=max(j-lag+1,0)
        x=X[:,j:j+1]
        if k==0:
            s=torch.zeros_like(D[:,:1])
            stream.append(s);rebuilt.append(s);naive.append(s);closest.append(s)
            continue
        row=torch.cat((X[:,k-1],D[:,k-1]),-1)
        mark=now()
        state=givens(state,row)
        out=prediction(state,x)
        times.append(now()-mark)
        stream.append(out)
        hist=X[:,:k]
        y=D[:,:k]
        mark=now()
        q,u=torch.linalg.qr(torch.cat((eye,hist),1),mode='reduced')
        newR=torch.cat((u,q[:,r:].mT@y),-1)
        rebuilt.append(prediction(newR,x))
        base_times.append(now()-mark)
        cues.append(torch.linalg.svdvals(u))
        naive.append(y.mean(1,keepdim=True))
        near=(x@hist.mT).argmax(-1)
        closest.append(y.gather(1,near[:,:,None].expand(-1,-1,y.size(-1))))
    sv=torch.cat(cues)
    ref=torch.cat(rebuilt,1)
    candidate=torch.cat(stream,1)
    err=(candidate-ref).norm()/ref.norm().clamp_min(1.e-24)
    assert err<1.e-9,err
    return dict(rotation=candidate,rebuild=ref,mean=torch.cat(naive,1),nearest=torch.cat(closest,1)),dict(
            relative_error=float(err),condition=qstats(sv[:,0]/sv[:,-1]),
            update_ms=sum(times),rebuild_ms=sum(base_times),known_lag=lag,
            measured_steps=len(times),trajectories=n)

def evaluate(m,tok,job,out,step):
    data=bank(job['evaluation_source'],'validation')
    e=flat(bank(job,'train'),'embedding').double()
    mu=e.mean(0)
    P,s=rsvd_right(e-mu,job['rank'])
    step()
    rows=[]
    for (b,c),v in data.items():
        h=v['hidden'].double()
        # At time of deployment each ID can directly retrieve this normalized
        # vector from an offline table. No PCA is run on a live request.
        X=torch.nn.functional.normalize((v['embedding'].double()-mu)@P,dim=-1)
        checks={};diag=[]
        for d in range(3):
            D=h[:,:,3]-h[:,:,d]
            # Delay one extra position beyond the minimum triangular dependency.
            pred,stats=solve(X,D,4-d,job['ridge'])
            diag.append(stats)
            for k,y in pred.items():
                target=(h[:,:,d]+job['scale']*y).bfloat16().view(-1,2048)
                outids=torch.cat([m.lm_head(q).argmax(-1) for q in target.split(128)]).view(len(h),32)
                checks.setdefault(k,[]).append(outids)
            step()
        summaries={k:check(v,torch.stack(vv,2),b) for k,vv in checks.items()}
        rows.append(dict(b=b,c=c,stats=diag,checks=summaries))
        print('QR',b,c,'extra waves',{k:sum(r['waves_delta']) for k,r in summaries.items()},
              'rel discrepancy',max(x['relative_error'] for x in diag))
    metrics={k+'_extra':sum(sum(x['checks'][k]['waves_delta']) for x in rows) for k in rows[0]['checks']}
    metrics.update(max_error=max(t['relative_error'] for z in rows for t in z['stats']))
    return dict(cases=rows,metrics=metrics,
                caveat='A greedy-trace predictor using only earlier finalized changes and the known current input. Update timings are batched screen diagnostics for a Python reference. Recomputing QR and Givens solve the same small regularized least-squares problem. No live latency claim.')
