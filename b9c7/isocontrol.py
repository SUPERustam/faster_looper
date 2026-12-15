from panel import metrics
from factor import *
def read_trace(label):
    t=torch.load(base/'traces'/(label+'.pt'),weights_only=True,mmap=True)
    return {k:t[k].cuda().float() for k in ['q','y','k','v']}|dict(slots=t['slots'],n=t['prompt'].size(1))
def fixed_factors():
    fs=[torch.load(base/'factors'/f'factors{w}.pt',map_location='cuda',weights_only=True) for w in range(4)]
    gs=[{k:torch.cat([f[axis][k] for f in fs]) for k in ['mu','ui','ud']} for axis in range(2)]
    q=torch.load(base/'fit/basis.pt',map_location='cuda',weights_only=True)
    w=torch.load(base/'diagonal/full.pt',map_location='cuda',weights_only=True)['w']
    def sample(x):return torch.stack([x[j,[(j*7+1)%16,(j*7+9)%16]] for j in range(24)]).flatten(0,1)
    return gs,[sample(w[:,a])[:,:,None,:] for a in range(2)],sample(q['q2'])[:,:,None,:]
def quant(x,bits):
    u=x.unflatten(-1,(4,32));l=2**(bits-1)-1
    s=bf(u.abs().amax(-1,keepdim=True)/l).clamp_min(1.e-9)
    return ((u/s).round().clamp(-l,l)*s).flatten(-2)
def control(t,label,fitvals,test=False):
    fs,ws,q2=fitvals
    n=t['n'];T=n-64;D=128
    a=t['slots']>=0;A=int(a.sum());U=len(a);J=A-int(a[:,3].sum())
    side=int((t['slots'][a]+65).sum())
    full=4*D*(A*T+side)
    x=[t[k][:,:,8:-87] for k in 'kv']
    # K and V are priced together in bytes per physical head over all schedule ticks.
    def emit(mode,r,bias,zs,unit,setup,levels):
        dk,dv=[(u-z).square() for u,z in zip(x,zs)]
        risk=((dk*q2).sum(-1)+dv.mean(-1)*100).amax(1)
        ix=risk.argsort(descending=True)
        for frac in levels:
            c=round(T*frac/16)*16
            mk=torch.zeros_like(risk,dtype=torch.bool).scatter_(1,ix[:,:c],True)[:,None,:,None]
            def rec(name,u,z):
                ref=t[name];return torch.cat([ref[:,:,:8],torch.where(mk,u,z),ref[:,:,-87:]],2)
            e,d=metrics(t,*[rec(name,u,z) for name,u,z in zip('kv',x,zs)])
            count=(T-c)*unit+setup+4*D*(c*A+side)
            row=dict(label=label,n=n,mode=mode,r=r,bias=bias,exact=c,bytes=count,full=full,basis=setup,A=A,U=U,
                     err=float(e.sum()),den=float(d.sum()),by_stage=e.sum(0).tolist(),stage_den=d.sum(0).tolist())
            record('control',**row)
            if frac==.125 and mode in ['pair','mean','anchor','int'] and r in [0,4,6]:
                print(label,mode,r,c,round(count/full,4),round((row['err']/row['den'])**.5,4))
    emit('native',0,0,x,4*A*D,0,[0])
    emit('anchorRawDelta',128,0,[u[:,3:]+bf(u-u[:,3:]) for u in x],4*D*(U+J),0,[0])
    levels=[0,.0625,.125,.25,.375,.5,.75] if not test else [.0625,.125,.25]
    for mode in ['pair','mean','anchor']:
        if mode=='pair':z=[bf((u*w).sum(1,keepdim=True))*w for u,w in zip(x,ws)]
        if mode=='mean':z=[bf(u.mean(1,keepdim=True)).expand_as(u) for u in x]
        if mode=='anchor':z=[u[:,3:].expand_as(u) for u in x]
        # Fixed vector multiply path loads 4 FP32 coefficient vectors for each of K and V.
        emit(mode,0,0,z,4*D*U,8*D*4*U if mode=='pair' else 0,levels)
    for bits in [4,6,8]:
        emit('int',bits,0,[quant(u,bits) for u in x],A*2*(D*bits//8+8),0,[0,.0625,.125,.25,.375])
    for r in ([4,8,12,16,24,32,40,48,64] if not test else [4,8,12,16,24]):
        zs=[]
        for u,f in zip(x,fs):
            anchor=u[:,3:];bias=f['mu'][:,:3]-f['mu'][:,3:]
            zs.append(torch.cat([anchor+bias+proj(u[:,:3]-anchor-bias,bf(f['ud'][...,:r])),anchor],1))
        emit('delta',r,0,zs,4*(D*U+J*r),4*D*J*(r+1),[0,.0625,.125,.25])
    for style in ['cal','prefix']:
        if style=='cal':
            mus=[f['mu'] for f in fs];basis=[f['ui'] for f in fs]
        else:
            mus=[u.mean(2,keepdim=True) for u in x]
            basis=[eig(gram(u-mu))[1] for u,mu in zip(x,mus)]
        for r in ([16,24,32,40,48,56,64,72,80,88,96,112] if not test else [24,32,40,48,56,64,72]):
            for b in ([-8,0,8] if not test else [0,8]):
                zs=[mu+proj(u-mu,bf(w[...,:r+delta])) for u,mu,w,delta in zip(x,mus,basis,[b,-b])]
                emit(style,r,b,zs,4*A*r,4*D*A*(r+1),[0,.01,.0625,.125,.25,.375])

