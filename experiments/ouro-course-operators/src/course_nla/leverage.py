"""Low-rank row selection on the square-root draft probability matrix."""
import torch
from data import articles
from ledger import DATA,write
from tracebank import now,bank,flat,qstats,rsvd_right
from policy import check

def lists(m,tok,train,r):
    n=len(m.lm_head.weight)
    start=now()
    freq=torch.zeros(n, dtype=torch.int64)
    for doc in articles(DATA,'train'):
        x=tok.encode(doc,add_special_tokens=False,verbose=False)
        if x:freq.index_add_(0,torch.tensor(x),torch.ones(len(x),dtype=torch.int64))
    vocab=now()-start
    start=now()
    h=flat(train,'hidden')[:,:3].reshape(-1,2048)
    p=torch.cat([m.lm_head(t).float().softmax(-1) for t in h.split(256)])
    mass=p.sum(0); get=now()-start
    start=now()
    # Restrict output support by leverage of the top right singular subspace
    # of sqrt(P). Its ordinary column energies equal raw probability mass.
    V,s=rsvd_right(p.sqrt_(),r)
    leverage=V.square().sum(1)
    svd=now()-start
    assert abs(leverage.sum().item()-r)<.01
    ids=torch.arange(n,device='cuda')
    scores={'leverage':leverage,'mass':mass,'frequency':freq.cuda(),'contiguous':-ids}
    order={k:v.argsort(descending=True,stable=True) for k,v in scores.items()}
    return order,dict(freq_ms=vocab,scores_ms=get,svd_ms=svd,rank=r,largest=s[0].item(),
        last=s[r-1].item(),projection_mass=(s[:r].square().sum()/len(h)).item(),calibration=len(h))

def evaluate(m,tok,job,out,step):
    train=bank(job,'train')
    val=bank(job,'validation')
    step()
    order,setup=lists(m,tok,train,job['rank'])
    write(out/'orders.json',{k:v.tolist() for k,v in order.items()})
    step()
    result=[];W=m.lm_head.weight
    for b,c in val:
        data=val[b,c]
        h=data['hidden'][:,:,:3].reshape(-1,W.shape[1])
        full=torch.cat([m.lm_head(t) for t in h.split(256)])
        replay=(full.argmax(-1)!=data['arg'][:,:,:3].reshape(-1)).sum().item()
        # A subset argmax in native token ID order is stable under ties.
        for n in job['sizes']:
            for name,ids in order.items():
                idx=ids[:n].sort().values
                q=idx[full.index_select(1,idx).argmax(-1)].view(len(data['hidden']),32,3)
                rec=check(data,q,b)
                rec.update(b=b,c=c,method=name,rows=n,replay_diff=replay,n_touched=len(q)*31,
                           head_bank_mib=n*2048*2/2**20,ideal_heads_saved=(1-n/len(W))*rec['drafts_per_group'])
                result.append(rec)
                print('SHORTLIST',name,n,b,c,'delta',rec['delta_per_group'],'raw replay',replay,'retained',rec['retained'])
            step()
    metrics={}
    for name in order:
        records=[e for e in result if e['method']==name and e['rows']==job['sizes'][0]]
        metrics[name+'_waves']=sum(sum(e['waves_delta']) for e in records)
    metrics['replayed']=sum(r['replay_diff'] for r in result if r['method']=='leverage' and r['rows']==job['sizes'][0])
    return dict(cases=result,setup=setup,metrics=metrics,
       caveat='Only an offline screen. Earlier positions in a mixed verified wave retain the full head. Simulator replaces off-trajectory successors with sentinel values. Measure all real corrections on the deployed path.')
