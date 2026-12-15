"""Upper bounds for skipping blocks of intermediate vocabulary readouts.
Use real-valued relaxations on exact BF16 inputs. No certificate gates a live token.
"""
import torch
from tracebank import now,bank,flat,qstats,rsvd_right

def fit(x,W,r,randomized):
    start=now()
    mu=x.mean(0)
    X=x-mu
    if randomized:
        P,_=rsvd_right(X,r)
    else:
        _,U=torch.linalg.eigh(X.T@X)
        P=U[:,-r:].contiguous()
    T=W@P
    row_error=(W-T@P.T).norm(dim=1)
    shift=W@mu
    return mu,P,T,row_error,shift,dict(ms=now()-start,defect=(P.T@P-torch.eye(r,device=P.device,dtype=P.dtype)).norm().item())

def bound(x,fac):
    mu,P,T,wn,bias,info=fac
    v=x-mu
    q=v@P
    r=(v-q@P.T).norm(dim=1)
    return (q@T.T)+bias+r[:,None]*wn, r/v.norm(dim=1).clamp_min(1.e-30)

def excluded(ub,threshold,group):
    # Strict inequality. An exact tie can win by lowest ID.
    m=(ub<threshold[:,None])
    return torch.stack([m.double().mean(1),m.view(len(m),-1,group).all(-1).double().mean(1)],1)

def screen(W,H,a,f0,f1,group):
    keys=('static','previous','delta','winner_oracle','bf16_empirical')
    results={k:[] for k in keys}
    rn=W.norm(dim=1)
    deficit=[];prev_violation=[];res=[];constraints=[];flags=[]
    for i in range(0,len(H),96):
        u=H[i:i+96].double()
        d=u[:,1]-u[:,0]
        prev=u[:,0]@W.T
        curr=u[:,1]@W.T
        top=curr.max(1).values
        s0,_=bound(u[:,1],f0)
        s1=prev+d.norm(dim=1)[:,None]*rn
        s2,ratio=bound(d,f1);s2+=prev
        deficit.append(torch.stack([(curr-x).amax() for x in (s0,s1,s2)]))
        # Diagnostic only. Grant exact knowledge of BF16 rounding errors in each
        # row from the trace, never use these cushions in a deployed decoder.
        prevb=prev.bfloat16().double()
        currb=curr.bfloat16().double()
        actual=a[i:i+len(u)]
        flags.append((actual!=currb.argmax(1)).sum())
        naive=s2+(prevb-prev)
        prev_violation.append((naive<currb).sum())
        cushioned=naive+(prevb-prev).abs()+(currb-curr).abs()+1.e-8
        constraints.append((cushioned<currb).sum())
        for k,x in zip(keys,(s0,s1,s2,curr,cushioned)):
            results[k].append(excluded(x,top if k!='bf16_empirical' else currb.amax(1),group))
        res.append(ratio)
    stats={}
    for k,data in results.items():
        v=torch.cat(data)
        stats[k]=dict(row=qstats(v[:,0]),block=qstats(v[:,1]))
    return dict(n=len(H),skip=stats,relative_residual=qstats(torch.cat(res)),
        max_real_violation=torch.stack(deficit).amax(0).tolist(),
        unsafe_if_rounded_previous=sum(prev_violation).item(),cushion_breaches=sum(constraints).item(),
        bf16_round_vs_native_id_changes=sum(flags).item())

def evaluate(m,tok,job,out,step):
    training=flat(bank(job,'train'),'hidden').double()
    val=bank(job,'validation')
    W=m.lm_head.weight.double()
    group=job['group'];r=job['rank']
    step()
    rows=[];cost=(r*(len(W)+W.shape[1])+3*len(W))/W.numel()
    for d in [1,2,3]:
        # A separate, centered basis per transition grants depth information free.
        f0=fit(training[:,d],W,r,False)
        f1=fit(training[:,d]-training[:,d-1],W,r,True)
        step()
        for (b,c),v in val.items():
            h=v['hidden'].flatten(0,1)[:,d-1:d+1]
            a=v['arg'].flatten(0,1)[:,d]
            row=screen(W,h,a,f0,f1,group)
            row.update(b=b,c=c,depth=d+1,setup_static=f0[-1],setup_delta=f1[-1])
            rows.append(row)
            sk=row['skip']
            print('BOUND',b,c,d+1,{k:round(p['block']['mean'],8) for k,p in sk.items()},
                  'row',sk['delta']['row']['mean'],'residual',row['relative_residual']['median'])
            step()
    # Do not count the fourth (full output) readout as a potential saving.
    use=[x for x in rows if x['depth']<4]
    def avg(k,kind='block'):
        return sum(x['skip'][k][kind]['mean']*x['n'] for x in use)/sum(x['n'] for x in use)
    metrics=dict(delta_pct=100*avg('delta'),row_pct=100*avg('delta','row'),
                 previous_pct=100*avg('previous'),static_pct=100*avg('static'),
                 net_pct=100*(avg('delta')-cost),oracle_pct=100*avg('winner_oracle'),
                 violations=sum(x['cushion_breaches'] for x in rows),validation_positions=sum(x['n'] for x in use)//2)
    return dict(cases=rows,metrics=metrics,minimum_relative_words=cost,
        caveat='Optimistic real-arithmetic threshold. No BF16 execution proof. Empirical cushions granted for free. Cost counts only ideal BF16 words for P, WP, bias, norm and previous scores. It ignores packing, lower-witness, correction and retention costs. Some incumbent waves share a full final readout.')
