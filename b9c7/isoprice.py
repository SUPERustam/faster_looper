"""Audit at an equal logical KV payload cap. No live speed is inferred here."""
from isocontrol import *
def parameters():
    fs,w,q=fixed_factors()
    for j in range(4):
        t=torch.load(base/'factors'/f'factors{j}.pt',map_location='cuda',weights_only=True)
        for a in range(2):
            for k in ['u','e']:
                if j==0:fs[a][k]=[]
                fs[a][k].append(t[a][k])
    for f in fs:
        for k in ['u','e']:f[k]=torch.cat(f[k])
    return fs,w
def iso(t,label,fitvals,q,frozen=None):
    fs,ws=fitvals
    n=t['n'];T=n-64;D=128
    a=t['slots']>=0;A=int(a.sum());U=int(a.any(-1).sum());J=A-int(a[:,3].sum())
    side=int((t['slots'][a]+65).sum())
    full=4*D*(A*T+side);maxunit=4*D*A
    # Inactive tails can occur in unbalanced batches. The replay is priced at one prompt.
    x=[t[k][:,:,8:-87] for k in 'kv']
    q=q[:,:,-16:].float()
    native_probs=(q@x[0].mT/D**.5).softmax(-1)
    true_mass=native_probs.mean(2).amax(1)
    def score(z):
        gz=(q@z[0].mT/D**.5).softmax(-1)
        dv=(x[1]-z[1]).square().mean(-1).sqrt()
        return ((gz-native_probs).abs()+5*(gz+native_probs)*dv[:,:,None]).mean(2).amax(1)
    target=[round(T*z/16)*16 for z in [.125,.25,.5]]
    # Every physical head contains its own 128x4 FP32 restore coefficients for K and V.
    budgets={c:4*D*(U*(T-c)+A*c+side)+8*D*4*U for c in target}
    def needed(mode,r=0,bias=0):
        return frozen is None or (mode,r,bias) in frozen
    def trial(mode,z,unit,setup,r=0,bias=0,mass=False,raw=False):
        if not needed(mode,r,bias):return
        options=[]
        for c0,budget in budgets.items():
            left=budget-4*D*side-setup-unit*T
            if raw:
                if c0!=target[0]:continue
                c=0
            elif left<0 or maxunit<=unit:
                # Insufficient even with zero corrections. Explicit rather than
                # dropping the request. Retain the underfit point for diagnostics.
                c=0
            else:c=min(T,left//(maxunit-unit))
            count=(T-c)*unit+setup+4*D*(c*A+side)
            options.append((c0,c,count,budget))
        if not options:return
        sorted_ix=(true_mass if mass else score(z)).argsort(descending=True) if any(c for _,c,_,_ in options) else None
        for c0,c,count,budget in options:
            mask=torch.zeros_like(true_mass,dtype=torch.bool)
            if c:mask.scatter_(1,sorted_ix[:,:c],True)
            def rec(name,u,v):
                ref=t[name];return torch.cat([ref[:,:,:8],torch.where(mask[:,None,:,None],u,v),ref[:,:,-87:]],2)
            e,d=metrics(t,*[rec(name,u,v) for name,u,v in zip('kv',x,z)])
            row=dict(label=label,n=n,mode=mode,r=r,bias=bias,exact=c,target=c0,bytes=count,budget=budget,fits=count<=budget,full=full,basis=setup,A=A,U=U,
                     err=float(e.sum()),den=float(d.sum()),by_stage=e.sum(0).tolist(),stage_den=d.sum(0).tolist())
            record('priced',**row)
            if c0==target[0] and mode in ['pair','mean','anchor','int','delta','pairmass','cal','prefix'] and r in [0,4,6,40] and not bias:
                print(label,mode,r,c,round(count/full,4),round((row['err']/row['den'])**.5,5),row['fits'])
    trial('native',x,maxunit,0,raw=True)
    trial('rawDelta',[u[:,3:]+bf(u-u[:,3:]) for u in x],4*D*(U+J),0,raw=True)
    for mode in ['pair','mean','anchor']:
        if mode=='pair':z=[bf((u*w).sum(1,keepdim=True))*w for u,w in zip(x,ws)]
        if mode=='mean':z=[bf(u.mean(1,keepdim=True)).expand_as(u) for u in x]
        if mode=='anchor':z=[u[:,3:].expand_as(u) for u in x]
        trial(mode,z,4*D*U,8*D*4*U if mode=='pair' else 0)
        if mode=='pair':trial(mode+'mass',z,4*D*U,8*D*4*U,mass=True)
    for bits in [2,3,4,5,6,7,8]:
        if needed('int',bits):trial('int',[quant(u,bits) for u in x],A*2*(D*bits//8+8),0,bits)
        if needed('intDelta',bits):trial('intDelta',[u[:,3:]+quant(u-u[:,3:],bits) for u in x],4*D*U+J*2*(D*bits//8+8),0,bits)
    for r in [2,4,8,12,16,24,32,40,48,56,64,80]:
        if not needed('delta',r):continue
        zs=[]
        for u,f in zip(x,fs):
            anchor=u[:,3:];bias=f['mu'][:,:3]-f['mu'][:,3:]
            zs.append(torch.cat([anchor+bias+proj(u[:,:3]-anchor-bias,bf(f['ud'][...,:r])),anchor],1))
        trial('delta',zs,4*(D*U+J*r),4*D*J*(r+2),r)
    for style in ['cal','prefix']:
        if style=='cal':
            mus=[f['mu'] for f in fs];basis=[f['ui'] for f in fs]
        else:
            mus=[u.mean(2,keepdim=True) for u in x]
            basis=[eig(gram(u-mu))[1] for u,mu in zip(x,mus)]
        for r in [16,24,32,40,48,56,64,72,80,88]:
            for b in [-8,0,8,16]:
                if not needed(style,r,b):continue
                zs=[mu+proj(u-mu,bf(w[...,:r+delta])) for u,mu,w,delta in zip(x,mus,basis,[b,-b])]
                trial(style,zs,4*A*r,4*D*A*(r+2),r,b)
    for r in [48,64,80,96,112,128,144,160,192]:
        for p in [0,4,12,24]:
            if not needed('shared',r,p):continue
            zs=[decode(u,f,'shared',r,p,0,factor(f,'shared',r,p)) for u,f in zip(x,fs)]
            trial('shared',zs,4*(U*r+A*p),4*D*A*(r+p+2),r,p)

