from panel import *
def repair(t,zs,keep,score):
    # shared exception mask for post-RoPE K and V. All other rows are retained as common factors
    if not keep:return zs
    nc=score.shape[-1]
    ix=score.topk(round(keep*nc),dim=-1).indices
    mask=torch.zeros_like(score,dtype=torch.bool).scatter_(-1,ix,True)
    return [torch.where(mask[:,None,:,None],t[name][:,:,8:-87],z) for name,z in zip('kv',zs)]
@torch.inference_mode()
def run():
    fs=torch.load(base/'factors'/f'factors{worker}.pt',map_location='cuda',weights_only=True)
    tr=[read('train'+str(j)+'_0') for j in range(4)]
    cal=[torch.cat([t[name][:,:,8:-87] for t in tr],2) for name in 'kv']
    # Channel scaling for a diagonal approximation of the query-induced metric
    qvar=torch.cat([t['q'] for t in tr],2).square().mean(2,keepdim=True)/128
    coeff={}
    for off in [0,1,2]:
        for j,x in enumerate(cal):
            a=x[:,off:].flatten(-2)
            coeff[off,j]=eig(a@a.mT)[1][:,:,:1,None]
    torch.save(dict(coeff=coeff,qvar=qvar),out/f'scales{worker}.pt')
    del cal,tr
    for j in range(4):
        for ix in [0,1,2]:
            label=f'validation{j}_{ix}';t=read(label);n=t['n'];T=n-64
            a=t['slots']>=0;A=int(a.sum());U=len(a)
            x=[t[name][:,:,8:-87] for name in 'kv']
            def report_result(mode,zs,cost,off=0,keep=0):
                k,v=[torch.cat([t[name][:,:,:8],z,t[name][:,:,-87:]],2) for name,z in zip('kv',zs)]
                e,d=metrics(t,k,v)
                side=int((t['slots'][a]+65).sum())
                bo=(cost+side)/(T*A+side)
                record('exc'+str(worker),label=label,n=n,mode=mode,off=off,keep=keep,ratio=bo,err=float(e.sum()),den=float(d.sum()),per=e.sum(0).tolist(),perden=d.sum(0).tolist())
                return round(float((e.sum()/d.sum()).sqrt()),4)
            brief={}
            for scope in ['cal','prompt']:
                mus=[f['mu'] for f in fs] if scope=='cal' else [u.mean(-2,keepdim=True) for u in x]
                us=[f['ui'] for f in fs] if scope=='cal' else [eig(gram(u-mu))[1] for u,mu in zip(x,mus)]
                for r in [48,64,80,96,112,120]:
                    zs=[mu+proj(u-mu,bf(b[...,:r])) for u,mu,b in zip(x,mus,us)]
                    cost=A*(r*(T+128)/128+1)
                    e=report_result(scope+str(r),zs,cost)
                    if r==64:
                        brief[scope]=e
                        for axis in [0,1]:
                            ab=x.copy();ab[axis]=zs[axis]
                            brief[scope+'kv'[axis]]=report_result(scope+'kv'[axis],ab,(cost+A*T)/2)
                        score=((x[0]-zs[0]).square()*qvar).sum(-1).amax(1)
                        for keep in [.01,.1]:
                            brief[scope+str(keep)]=report_result(scope+'fix',repair(t,zs,keep,score),cost+A*keep*(T-r*T/128),keep=keep)
            for off in [0,1,2]:
                L=int(a[:,off:].sum());V=int(a[:,off:].any(1).sum())
                for mt in ['mean','last','rank1']:
                    zs=[]
                    for axis,u in enumerate(x):
                        v=u[:,off:]
                        if mt=='mean':z=bf(v.mean(1,keepdim=True)).expand_as(v)
                        if mt=='last':z=v[:,-1:].expand_as(v)
                        if mt=='rank1':
                            w=coeff[off,axis];z=bf((v*w).sum(1,keepdim=True))*w
                        zs.append(torch.cat([u[:,:off],z],1))
                    basecost=T*(A-L+V)
                    e=report_result(mt,zs,basecost,off)
                    if mt=='last':continue
                    brief[mt+str(off)]=e
                    dk,dv=[(u-z).square() for u,z in zip(x,zs)]
                    score=((dk*qvar).sum(-1)+dv.mean(-1)/.01).amax(1)
                    for keep in [.01,.0625,.125,.25,.5]:
                        f=repair(t,zs,keep,score)
                        e=report_result(mt+'fix',f,basecost+keep*T*(L-V),off,keep)
                        if keep==.125:brief[mt+str(off)+'fix']=e
            if ix==0:print(worker,label,brief)
        if not worker:report(step=j+1,of=4,m={'relative_error':e})
run()
