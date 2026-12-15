"""An optimistic test of deleting complete 128-position attention blocks.
Assume real softmax followed by one BF16 rounding and a free true denominator.
"""
import torch,math
from tracebank import load,now,qstats
from kv_update import right,cov

def group(x):
    return x.flatten(0,1).double()

def features(z,c):
    K=z['k'][0].double()
    return group(torch.cat([K[1:,:,:c]-K[:-1,:,:c],K[:-1,:,:c]],-1))

def boundary(Y):
    bf=Y.bfloat16()
    a=bf.double()
    word=bf.view(torch.int16)
    lower=(word-1).view(torch.bfloat16).double()
    upper=(word+1).view(torch.bfloat16).double()
    # In negative numbers the word order is reversed. At either signed zero
    # the rounding interval has half width 2**-134.
    d=torch.minimum((Y-(lower+a)*.5).abs(),(Y-(upper+a)*.5).abs())
    return torch.where(a==0,2.**-134-Y.abs(),d).clamp_min(0.)

def study(z,c,B,block):
    Q=z['q'][0].permute(1,2,0,3).double()
    K=z['k'][0].double()
    q=group(Q[1:]);qp=group(Q[:-1])
    k=group(K[1:]);kp=group(K[:-1])
    v=group(z['v'][0,1:])
    n,t,d=q.shape
    scale=1./math.sqrt(d)
    s=(q@k.mT)*scale
    pos=torch.arange(c+t,device=q.device)
    s.masked_fill_(pos[None,None,:]>(c+torch.arange(t,device=q.device))[None,:,None],-torch.inf)
    logz=s.logsumexp(2,keepdim=True)
    p=s.softmax(2)
    y=p@v
    margin=boundary(y)
    m=c//block
    P=p[:,:,:c].reshape(n,t,m,block)
    mass=P.sum(-1)
    V=v[:,:c].reshape(n,m,block,d)
    part=(P.transpose(1,2)@V).transpose(1,2)
    residual=(y[:,:,None,:]-part)/(1-mass[:,:,:,None]).clamp_min(1.e-30)
    equal=(residual.bfloat16().view(torch.int16)==y[:,:,None,:].bfloat16().view(torch.int16)).all(-1)&(mass<1.-1.e-10)
    radius=torch.maximum(V.amax(2)[:,None]-y[:,:,None,:],y[:,:,None,:]-V.amin(2)[:,None])
    # If omitted mass is p_i for tile i then the omitted normalized sum has
    # error <= sum p_i*radius_i/(1-sum p_i) coordinatewise. We grant the
    # exact output for measuring rounding slack. This cannot be a runtime win.
    charge=1+(radius/margin[:,:,None,:].clamp_min(1.e-45)).amax(-1)
    charge=torch.where((margin.amin(-1)==0)[:,:,None],torch.full_like(charge,float('inf')),charge)
    a=features(z,c)
    b=torch.cat([q,q-qp],-1)
    sp=(qp@kp[:,:c].mT)*scale
    u=a@B;r=b@B
    norm=lambda x:x.norm(dim=-1,keepdim=True)
    plain=scale*(norm(q)@norm(k[:,:c]).mT)
    delta=sp+scale*(norm(b)@norm(a).mT)
    projected=sp+scale*(r@u.mT+norm(b-r@B.mT)@norm(a-u@B.mT).mT)
    out={}
    for name,bound in [('norm',plain),('delta',delta),('svd',projected),('mass_oracle',s[:,:,:c])]:
        slack=float((bound-s[:,:,:c]).amin())
        assert slack>-1.e-7
        ub=(bound.reshape(n,t,m,block).logsumexp(-1)-logz).clamp_max(0.).exp()
        cost=ub*charge
        one=cost<1.
        joint=cost.sort(-1).values.cumsum(-1)<1.
        out[name]=dict(solo=int(one.sum()),safe_set=int(joint.sum()),min_slack=slack,contradictions=int((one&~equal).sum()))
    return dict(blocks=mass.numel(),actual_single=int(equal.sum()),queries=n*t,
                mass=qstats(mass),rounding_gap=qstats(margin.amin(-1)),methods=out)

def evaluate(m,tok,job,out,step):
    c=8192
    grams={}
    for j in range(3):
        data=load(job,f'kv_train_1_{c}_{j}.pt')
        for layer,z in data.items():
            grams[layer]=grams.get(layer,0)+cov(features(z,c))
        step()
    t=now()
    bases={key:right(G,job['rank'])[0] for key,G in grams.items()}
    cost=now()-t
    results=[]
    for j in range(3):
        data=load(job,f'kv_validation_1_{c}_{j}.pt')
        for layer,z in data.items():
            rec=study(z,c,bases[layer],job['block'])
            results.append(dict(layer=layer,group=j,**rec))
            print('TAIL',j,layer,rec['actual_single'],{k:v['safe_set'] for k,v in rec['methods'].items()})
            step()
    total=sum(x['blocks'] for x in results)
    rates={k+'_pct':100*sum(x['methods'][k]['safe_set'] for x in results)/total for k in results[0]['methods']}
    return dict(cases=results,metrics=dict(blocks=total,actual_pct=100*sum(x['actual_single'] for x in results)/total,
        contradictions=sum(a['contradictions'] for x in results for a in x['methods'].values()),**rates),
        eig_ms=cost,scope='Attention operator study on 3 prompts, 3 layers, 4 heads and passes 2 through 4 at 1x8192. FP64 surrogate with a single BF16 rounding. Individual successful deletions cannot be added. Certified set counts use one sufficient joint bound with free scores, denominator and output. No claim for fused reductions.')
