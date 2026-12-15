"""An offline, optimistic ambiguity screen for the four-pass argmax.
Never substitutes an unproven error envelope in a decoder.
"""
import torch
from tracebank import now,bank,flat,qstats,rsvd_right

def stats(z):
    return {'rate':float(z.double().mean()),'count':int(z.sum()),'n':z.numel()}

def assess(mid,rad,exact,realbend,native,ntokens,b):
    # Monotonic rounding converts real enclosures to native-score enclosures.
    low=(mid-rad).bfloat16().double()
    high=(mid+rad).bfloat16().double()
    winners=high>=low.amax(1,keepdim=True)
    count=winners.sum(1)
    ids=torch.arange(low.size(1),device=low.device)
    def decide(lo,hi):
        i=lo.argmax(1)
        best=lo.gather(1,i[:,None])
        defeats=(hi>best)|((hi==best)&(ids[None,:]<i[:,None]))
        defeats.scatter_(1,i[:,None],False)
        return ~defeats.any(1),i
    def simultaneous(ok):
        return stats(ok.reshape(-1,ntokens,b).all(2))
    raw,who=decide(low,high)
    replenished,chosen=decide(torch.where(winners,(exact-realbend).bfloat16().double(),low),
                               torch.where(winners,(exact+realbend).bfloat16().double(),high))
    # Impossible to pay for all rows, so cap the free sparse verification at 16.
    ok=raw|((count<=16)&replenished)
    mistakes=((who!=native)&raw)|((chosen!=native)&ok&~raw)
    return dict(single=stats(raw),joint=simultaneous(raw),after=stats(ok),joint_after=simultaneous(ok),
                mistakes=int(mistakes.sum()),counts=count.tolist(),radius=float(rad.mean()),
                min_slack=float((rad-(exact-mid).abs()).amin()))

def evaluate(m,tok,job,out,step):
    W=m.lm_head.weight.double()
    scale=W.abs().amax(1).clamp_min(1.e-20)/127
    Q=(W/scale[:,None]).round()*scale[:,None]
    E=W-Q
    train=flat(bank(job,'train'),'hidden')[:,3].double()
    val=bank(job,'validation')
    step()
    t=now()
    r=job['rank']
    P,_=rsvd_right(train,r)
    T=E@P
    er=E-T@P.T
    # Group by activation energy and compare block Cauchy with the SVD.
    idx=train.square().mean(0).argsort()
    def grouped(z):
        return z.index_select(1,idx).view(len(z),job['groups'],-1).norm(dim=2)
    En=E.norm(dim=1);Wn=W.norm(dim=1);Qn=Q.norm(dim=1);Er=er.norm(dim=1)
    Eg=grouped(E)
    setup=now()-t
    # Conservative forward model for sequential accumulation. It is an
    # explicit hypothesis, not a vendor contract for tensor-core arithmetic.
    u=2.**-23; gamma=2048*u/(1-2048*u)
    results=[]; step()
    for (b,c),v in val.items():
        # Leave the last step full, as it must return the actual logits.
        X=v['hidden'][:,:31,3].view(-1,b,31,2048).transpose(1,2).reshape(-1,2048).double()
        a=v['arg'][:,:31,3].view(-1,b,31).transpose(1,2).flatten()
        variants=['plain','block','projected']
        rec={k:[] for k in variants}
        for j in range(0,len(X),64):
            x=X[j:j+64];winner=a[j:j+len(x)]
            exact=x@W.T;approx=x@Q.T
            pn=x@P;norm=x.norm(dim=1,keepdim=True)
            # Charge a nonzero FP32-accumulation envelope on both operands.
            # Ignore all extra rounding of the residual projection to make a
            # favourable screen for this method only.
            werr=gamma*norm*Wn[None,:]+2.**-110
            qerr=gamma*norm*Qn[None,:]+2.**-110
            correction=pn@T.T
            rnorm=(x-pn@P.T).norm(dim=1,keepdim=True)
            # Tail pad for the last chunk is unnecessary, groups stay aligned.
            for k,estimate,radius in [('plain',approx,norm*En[None,:]),
                          ('block',approx,grouped(x)@Eg.T),('projected',approx+correction,rnorm*Er[None,:])]:
                info=assess(estimate,radius+werr+qerr+1.e-9,exact,werr,winner,1,b)
                rec[k].append(info)
        step()
        for k,parts in rec.items():
            n=len(X)
            words=(.5+(job['groups'] if k=='block' else r if k=='projected' else 1)/2048
                     +(r/len(W) if k=='projected' else 0))
            count=torch.tensor(sum([p['counts'] for p in parts],[]),device='cuda')
            row=dict(b=b,c=c,method=k,n=n,candidates=qstats(count),top16=int((count<=16).sum()),
                     mistakes=sum(p['mistakes'] for p in parts),min_slack=min(p['min_slack'] for p in parts),
                     avg_radius=sum(p['radius']*len(p['counts']) for p in parts)/n)
            for name in ['single','after','joint','joint_after']:
                row[name]=sum(p[name]['count'] for p in parts)/sum(p[name]['n'] for p in parts)
            row.update(ideal_immediate_net=100*(row['joint']-words),ideal_rescore_net=100*(row['joint_after']-words))
            print('CERT',b,c,k,'mean candidates',row['candidates']['mean'],'immediate',row['joint'],'rescored',row['joint_after'],'incorrect',row['mistakes'])
            results.append(row)
    summary={}
    for k in variants:
        matches=[row for row in results if row['method']==k]
        summary[k+'_net']=sum(x['ideal_rescore_net'] for x in matches)/len(matches)
        summary[k+'_immediate']=sum(x['ideal_immediate_net'] for x in matches)/len(matches)
    summary['mistakes']=sum(x['mistakes'] for x in results)
    return dict(cases=results,metrics=summary,setup_ms=setup,gamma=gamma,
       scope='Only the verified greedy decision at steps 1 to 31. Exact projection and scaled int8 coefficients granted. Free rescoring of at most 16 ambiguous rows with an exact real dot and a conservative stock summation envelope. Native BF16 winners observed on the validation traces. Excludes kernel overhead and final logits. No proof of vendor kernel, no speed claim.')
