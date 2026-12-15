"""Streaming truncated right singular subspaces of loop-to-anchor KV residuals."""
import math,torch
from tracebank import load,now,qstats

def arrays(z):
    # All tensors aligned by depth, head and absolute token. Only history is compressed.
    kv=torch.cat((z['k'][0],z['v'][0]),-1).float()
    anchor=kv[0:1].expand(3,-1,-1,-1).flatten(0,1)
    target=kv[1:].flatten(0,1)
    q=z['q'][0,:,1:].permute(1,2,0,3).flatten(0,1).float()
    return q,anchor,target

def right(gram,r):
    # A 256-wide feature spectrum. FP64 for spectral diagnostics. Orthonormal
    # eigenvectors supply right singular vectors. Clamp tiny negative roundoff.
    e,u=torch.linalg.eigh(gram)
    return u[:,:,-r:].contiguous(),e.clamp_min(0)

def cov(a):
    x=a.double()
    return x.mT@x

def update(d,r):
    # A truncated prefix sketch can be updated by stacking the previous
    # singular rows and a new chunk. Form its tiny right Gram implicitly.
    gram=None
    for p in d.split(1024,dim=1):
        block=cov(p)
        if gram is not None:block+=gram
        v,e=right(block,r)
        t=v*e[:,-r:].sqrt().unsqueeze(1)
        gram=t@t.mT
    return v

def response(q,kv,c):
    k,v=kv.chunk(2,-1)
    logits=(q@k.mT)/math.sqrt(128)
    pos=torch.arange(k.size(1),device=k.device)
    lengths=c+torch.arange(q.size(1),device=q.device)
    logits.masked_fill_(pos[None,:]>lengths[:,None],-torch.inf)
    return logits.softmax(-1)@v

def compare(q,anchor,actual,basis,ref,c):
    start=now()
    diff=actual[:,:c]-anchor[:,:c]
    data=actual.clone()
    if basis is None: rebuilt=anchor[:,:c]
    else:
        f=basis.float()
        coeff=diff@f
        rebuilt=anchor[:,:c]+coeff@f.mT
    data[:,:c]=rebuilt.bfloat16()
    reconstruct=now()-start
    y=response(q,data,c)
    err=(y-ref).norm(dim=-1)/ref.norm(dim=-1).clamp_min(1.e-20)
    miss=(y.bfloat16()!=ref.bfloat16())
    return dict(relative=qstats(err),bf16_bad=miss.double().mean().item(),
                exact_vectors=(~miss.any(-1)).sum().item(),reconstruct_ms=reconstruct,
                kv_bad=(data[:,:c]!=actual[:,:c]).double().mean().item(),
                residual_relative=qstats((rebuilt-actual[:,:c]).norm(dim=(1,2))/diff.norm(dim=(1,2))))

def evaluate(m,tok,job,out,step):
    c=8192;r=job['rank']
    gram={}
    for j in range(3):
        data=load(job,f'kv_train_1_{c}_{j}.pt')
        for i in job['layers']:
            _,a,t=arrays(data[i])
            gram[i]=gram.get(i,0)+cov(t[:,:c]-a[:,:c])
        step()
    fixed={i:right(v,r)[0] for i,v in gram.items()}
    rows=[]
    for j in range(3):
        data=load(job,f'kv_validation_1_{c}_{j}.pt')
        for i in job['layers']:
            q,a,t=arrays(data[i])
            assert t.shape==(12,8224,256) and q.shape==(12,32,128)
            diff=t[:,:c]-a[:,:c]
            start=now()
            stream=update(diff,r)
            inc=now()-start
            start=now()
            opt,e=right(cov(diff),r)
            batch=now()-start
            tail=e[:,:-r].sum(1).sqrt()
            rounding=(t[:,:c].double().abs()/256+2.**-133).norm(dim=(1,2))
            need=(e.cumsum(1)>rounding[:,None].square()).sum(1)
            ref=response(q,t,c)
            angles=torch.linalg.svdvals(stream.mT@opt).clamp(0,1).acos().rad2deg()
            row=dict(layer=i,group=j,incremental_ms=inc,batch_ms=batch,min_necessary_rank=qstats(need),
                     ratio=qstats(tail/rounding),angles=qstats(angles))
            for k,sub in [('anchor',None),('fixed',fixed[i]),('incremental',stream),('prefix_svd',opt)]:
                row[k]=compare(q,a,t,sub,ref,c)
            rows.append(row)
            print('KV',j,i,'attn errors',{k:row[k]['relative']['median'] for k in ('anchor','fixed','incremental','prefix_svd')},
                  'min rank',row['min_necessary_rank']['minimum'],'stream ms',inc)
            step()
    measure={k+'_error_pct':100*sum(x[k]['relative']['mean'] for x in rows)/len(rows)
             for k in ('anchor','fixed','incremental','prefix_svd')}
    measure.update(min_rank=min(x['min_necessary_rank']['minimum'] for x in rows),
                   exact_vectors=sum(x['incremental']['exact_vectors'] for x in rows),
                   n_queries=len(rows)*12*32)
    return dict(cases=rows,metrics=measure,ideal_storage_fraction=(256+3*r+3*256*r/c)/1024,
                caveat='Single BF16 cast after a real rank-r update, one immutable past anchor. New rows kept exact. Full precision coefficients granted. FP32 explicit causal softmax on real trace queries. Saving historical reads needs anchor sharing between different loop depths. Timing is sampled head setup only, no deployment claim.')
