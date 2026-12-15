"""An explicitly conditional certificate cost, never used to claim exact logits."""
import torch
from rounding import encode,micro,_readout
from tracebank import now,bank,flat

def head(x,q,s):
    b=len(x)
    y=torch.empty(b,len(q),dtype=torch.float32,device='cuda')
    _readout[(len(q)//64,)](x,q,s,y,b,len(q),64,128,num_warps=4,num_stages=3)
    return y

def assess(lower,upper,idx,tail):
    # The smallest token ID wins equal rounded scores.
    best=lower.amax(1,keepdim=True)
    arg=torch.where(lower==best,idx,49152).amin(1,keepdim=True)
    higher=(upper>best)|((upper==best)&(idx<arg))
    reject=(higher&(idx!=arg)).any(1,keepdim=True)|(best<=tail)
    safe=(~reject)&torch.isfinite(best)&torch.isfinite(tail)
    return arg[:,0],safe[:,0]

def evaluate(m,tok,job,out,step):
    data=bank(job['evaluation_source'],'validation')
    h=flat(bank(job,'train'),'hidden')[:,3].double()
    t=now()
    W=m.lm_head.weight.contiguous()
    q,s=encode(W)
    approx=q.double()*s.double()[:,None]
    E=W.double()-approx
    wn=W.double().norm(dim=1)
    qn=approx.norm(dim=1)
    u=2.**-23
    gamma=2056*u/(1-2056*u)
    # This includes the dequant scale and explicit coefficient rounding pad.
    # It assumes a normal-range stock FP32 accumulation model.
    factor=1.0001
    rounding=((wn+qn)*gamma*factor).float()
    full=(E.norm(dim=1)*factor).float()+rounding
    order=h.square().mean(0).argsort()
    def grouped(z):
        return z.index_select(1,order).reshape(len(z),16,128).norm(dim=2)
    blocks=(grouped(E)*factor).float().T.contiguous()
    repair=(2*wn*gamma*factor).float()
    prep_ms=now()-t
    def certify(x,variant):
        y=head(x,q,s)
        norm=x.float().norm(dim=1,keepdim=True)
        if variant=='block':
            r=grouped(x.float())@blocks+norm*rounding
        else:
            r=norm*full
        high=(y+r+1.e-6).bfloat16()
        rivals,idx=torch.topk(high,17,sorted=True)
        ids=idx[:,:16]
        raw=W.index_select(0,ids.flatten()).view(len(x),16,2048)
        exact=(raw.float()*x[:,None,:].float()).sum(2)
        err=norm*repair[ids]+1.e-6
        return assess((exact-err).bfloat16(),(exact+err).bfloat16(),ids,rivals[:,16:])
    step()
    # Adversarial ties, unresolved competing interval, equal possible outsider
    # and nonfinite endpoints must follow the conservative route.
    lower=torch.tensor([[3,3],[3,2],[3,3],[float('nan'),2]],device='cuda')
    upper=lower.clone();upper[1,1]=4
    idx=torch.tensor([[5,1],[0,9],[2,1],[7,2]],device='cuda')
    win,ok=assess(lower,upper,idx,torch.tensor([[2],[1],[3],[0]],device='cuda'))
    assert ok.tolist()==[True,False,False,False] and win[0]==1
    results=[]
    for (b,c),val in data.items():
        X=val['hidden'][:,:31,3].view(-1,b,31,2048).transpose(1,2).reshape(-1,b,2048).contiguous()
        target=val['arg'][:,:31,3].view(-1,b,31).transpose(1,2).reshape(-1,b)
        dense=micro(lambda:m.lm_head(X[0]).argmax(-1))
        draft=micro(lambda:head(X[0],q,s).argmax(-1))
        for mode in ('plain','block'):
            ids=[];masks=[]
            for x in X:
                pred,ok=certify(x,mode)
                ids.append(pred);masks.append(ok)
            ids=torch.stack(ids);ok=torch.stack(masks)
            wrong=(ids!=target)
            frac=float(ok.all(1).double().mean())
            verify=micro(lambda:certify(X[0],mode))
            net=verify['median_us']+(1-frac)*dense['median_us']
            stats=dict(b=b,c=c,method=mode,n=target.numel(),steps=len(target),
                certified=int(ok.sum()),wrong_if_unchecked=int(wrong.sum()),
                wrong=int((ok&wrong).sum()),joint=frac,fallthrough=int((~ok.all(1)).sum()),
                dense=dense,draft=draft,verify=verify,modeled_net_us=net,
                modeled_saved_pct=100*(1-net/dense['median_us']))
            print('CERT-COST',b,c,mode,'certified',frac,'wrong',stats['wrong'],
                'dense_us',dense['median_us'],'verify_us',verify['median_us'],'with estimated replay',net)
            results.append(stats)
            step()
    return dict(cases=results,metrics=dict(best_net=max(row['modeled_saved_pct'] for row in results),
            wrong=sum(row['wrong'] for row in results),unique_targets=sum(row['n'] for row in results[::2]),
            min_coverage=min(row['joint'] for row in results)),setup_ms=prep_ms,gamma=gamma,
            scope='Optimistic model for the first 31 greedy choices. GPU event time, separate dense replay charged by observed rejection rate. Free branching, no blocked mixed-wave duties, no final logits. BF16 transfer assumes bounded normal FP32 reductions and is not a hardware proof.')
