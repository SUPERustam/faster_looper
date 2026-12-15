from dynamics import *
def gen(m,h,fn,chunk=1024):
    return torch.cat([fn(m.lm_head(z.bfloat16())) for z in h.split(chunk)])
def shortlist(m,h,k=16):
    return gen(m,h,lambda z:z.topk(k).indices)
def project(w,H,I):
    # Minimum-length correction that matches shortlisted logit differences
    rows=[]
    for h,idx in zip(H.split(1024),I.split(1024)):
        sub=w[idx].float()
        D=sub[:,1:]-sub[:,:1]
        g=D@D.mT
        rhs=D@h.unsqueeze(-1)
        tmp=torch.linalg.solve(g+1.e-6*torch.eye(g.size(-1),device=g.device),rhs)
        rows.append((D.mT@tmp).squeeze(-1))
    return torch.cat(rows)
def tick(y,t):
    lag=((y!=t)*torch.arange(1,4,device=t.device)[:,None]).amax(0)
    return 1+lag.float().mean()
def analyze(m,y):
    # Prefix logits are fixed. Every fourth-stage decision is retained.
    z=[gen(m,h,lambda t:t) for h in y]
    t=z[-1].argmax(1)
    orig=torch.stack([r.argmax(1) for r in z[:-1]])
    raw=float(tick(orig,t))
    print('raw',raw)
    record('gate',kind='base',depth=raw)
    scale=[0,.0625,.125,.25,.5,1.,2.,4.,100.]
    best=(99.,)
    def switch(p,jold,d):
        a=orig[p]
        gap=z[p].gather(1,a[:,None]).squeeze(1).float()-z[p].gather(1,jold[:,None]).squeeze(1).float()
        return torch.where(gap<d,jold,a)
    for i in scale:
        u=switch(1,orig[0],i)
        for j in scale:
            v=switch(2,u,j);draft=torch.stack([orig[0],u,v])
            depth=float(tick(draft,t))
            if depth<best[0]:best=(depth,i,j)
            record('gate',kind='threshold',tau2=i,tau3=j,depth=depth)
    print('threshold',best)
    oracle=torch.where((orig==t).cummax(0).values,t,orig)
    record('gate',kind='oracle_retain',depth=float(tick(oracle,t)))
    # Exact baseline top token is always included even at BF16 ties.
    short=torch.stack([torch.cat([a[:,None],v.topk(31).indices],1) for a,v in zip(orig,z)])
    for k in [1,2,4,8,16]:
        allowed=[(v.topk(k).indices==t[:,None]).any(1) if k>1 else (a==t) for a,v in zip(orig,z)]
        oracle=torch.where(torch.stack(allowed),t,orig)
        record('gate',kind='oracle_shortlist',k=k,depth=float(tick(oracle,t)))
    return t,orig,short
def test_short(m,y,I,w,r,target,baseline):
    trials=[.25,.5,1.,2.,4.,8.,16.]
    pred=[[] for _ in trials];basis=[]
    for idx,h,(l,v,e) in zip(I,y,w):
        left,right=l[:,:r].contiguous(),v[:r].contiguous()
        corr=(h@left)@right
        # Diagnostic only. Apply BF16 final-head rounding on the raw candidate set.
        dots=[[] for _ in trials]
        for x,u,i in zip(h.split(1024),corr.split(1024),idx.split(1024)):
            W=m.lm_head.weight[i].float()
            xs=torch.stack([x+a*u for a in trials],1).bfloat16().float()
            logits=(xs@W.mT).bfloat16()
            pos=logits.argmax(-1)
            cur=i.gather(1,pos)
            for vals,c in zip(dots,cur.T):vals.append(c)
        for p,c in zip(pred,dots):p.append(torch.cat(c))
        basis.append(float(e[:r].sum()/e.sum()))
    rows=[]
    for a,drafts in zip(trials,pred):
        p=torch.stack(drafts)
        good=(p==target).sum(1).tolist()
        u=[float(tick(torch.cat([p[:j],baseline[j:]],0),target)) for j in range(1,4)]
        rows.append(dict(alpha=a,r=r,depth=u[-1],depth_by_prefix=u,agree=good,energy=basis))
    return rows
@torch.inference_mode()
def run():
    report(phase='calibrate')
    m=load()
    h=torch.load(base/'dynamics/states.pt',map_location='cuda',weights_only=True)
    x=h['train'].float();y=h['valid'].float()
    S=torch.stack([shortlist(m,v) for v in x[:3]])
    t,baseline,I=analyze(m,y)
    report(phase='audit',step=0,of=4)
    for ix,k in enumerate([2,8,16,-8]):
        d=x[3:]-x[:3];ids=S[:,:,:abs(k)]
        if k<0:ids=ids.roll(197,1)
        R=project(m.lm_head.weight,d.flatten(0,1),ids.flatten(0,1)).reshape_as(d)
        print('contrast',k,'fraction',(R.square().sum((1,2))/d.square().sum((1,2))).tolist())
        gs=[grams(x[j],R[j]) for j in range(3)]+[grams(x[:3],R)]
        opts=[]
        for rho in [.01,.3,3.]:
            solutions=[solve(g,rho) for g in gs]
            for shared in (False,True):
                w=[solutions[-1]]*3 if shared else solutions[:3]
                for r in [16,128,512]:
                    rows=test_short(m,y[:3],I,w,r,t,baseline)
                    for a in rows:
                        row=dict(k=k,rho=rho,shared=shared,**a)
                        record('projected',**row);opts.append(row)
        top=sorted(opts,key=lambda z:z['depth'])[0]
        print('best',top)
        # Re-evaluate the winning abbreviated screen against the full native head.
        f=[solve(g,top['rho']) for g in gs]
        w=[f[-1]]*3 if top['shared'] else f[:3]
        p=[v+top['alpha']*forecast(v,ww,top['r'],1) for v,ww in zip(y[:3],w)]
        full=next(assess_dyn(m,y,{'proj'+str(k):p}))
        print('full',k,full['depth'])
        report(step=ix+1,m={'depth':full['depth']})
run()
