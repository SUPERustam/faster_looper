from common import *
def bf(x):return x.bfloat16().float()
def eig(c):
    w,u=torch.linalg.eigh(c.double())
    return w.flip(-1).float().clamp_min(0),u.flip(-1).float().contiguous()
def stack(x):return x.transpose(-3,-2).flatten(-2)
def split(x):return x.unflatten(-1,(4,128)).transpose(-3,-2)
def gram(x):return x.transpose(-1,-2)@x/x.size(-2)
def fit(x):
    mu=x.mean(-2,keepdim=True);x=x-mu
    g=gram(stack(x));e,u=eig(g);ei,ui=eig(gram(x));el,ul=eig(g[:,128:,128:])
    ed,ud=eig(gram(x[:,:3]-x[:,3:]))
    em,um=eig(gram(x-x.mean(1,keepdim=True)))
    return dict(mu=mu,u=u,e=e,ei=ei,ui=ui,ul=ul,ud=ud,um=um)
def factor(f,mode,s,p):
    if mode=='ind':return (bf(f['ui'][...,:p]),)
    if mode=='delta':return (bf(f['ud'][...,:p]),)
    if mode=='mean':return (bf(f['um'][...,:p]),)
    if mode in ('shared','joint','late'):
        start=128 if mode=='late' else 0
        u=f['ul'] if start else f['u']
        a=bf(u[...,:s]);h=len(u);g=4-start//128
        if not p:return a,None
        if start:
            # derive residual Gram from full covariance
            c=((f['u']*f['e'][:,None])@f['u'].mT)[:,128:,128:]
            r=c-(u[...,:s]@u[...,:s].mT)@c
        else:
            r=(u[...,s:]*f['e'][:,None,s:])@u[...,s:].mT
        c=torch.stack([r[:,128*i:128*i+128,128*i:128*i+128] for i in range(g)],1)
        return a,bf(eig(c)[1][...,:p])
def proj(x,a):return bf(x@a)@a.mT
def decode(x,f,mode,s,p,r,fac):
    # Diagnostic materialization, not a timing implementation.
    mu=f['mu'];x=x-mu
    if mode=='ind':z=proj(x,fac[0])
    elif mode=='delta':
        anchor=x[:,3:]
        z=torch.cat([anchor+proj(x[:,:3]-anchor,fac[0]),anchor],1)
    elif mode=='mean':
        anchor=bf(x.mean(1,keepdim=True))
        z=anchor+proj(x-anchor,fac[0])
    else:
        a,c=fac;off=int(mode=='late')
        group=x[:,off:]
        z=proj(stack(group),a).unflatten(-1,(4-off,128)).transpose(-3,-2)
        if p:z=z+proj(group-z,c)
        if off:z=torch.cat([proj(x[:,:1],bf(f['ui'][:,:1,:,:r])),z],1)
    return z+mu
def prices(slots,T,mode,s,p,r):
    a=slots>=0;A=int(a.sum());U=len(a);D=128
    L=int(a[:,1:].sum());V=int(a[:,1:].any(-1).sum())
    if mode=='ind':code=A*p;mat=A*p;space=4*p
    if mode=='delta':code=U*D+(A-int(a[:,3].sum()))*p;mat=code-U*D;space=D+3*p
    if mode=='mean':code=U*D+A*p;mat=A*p;space=D+4*p
    if mode in ('shared','joint'):code=U*s+A*p;mat=A*(s+p);space=s+4*p
    if mode=='late':code=(A-L)*r+V*s+L*p;mat=(A-L)*r+L*(s+p);space=r+s+3*p
    # per head K and V combined, include mean and full-precision side rows
    side=int((slots[a]+65).sum())
    return dict(bytes=4*(code*T+mat*D+side*D+A*D),full=4*(A*T+side)*D,storage=4*(space*T+4*64*D),code=code*4*T,mat=mat*4*D)
def configs(h,T):
    a=h>=0;A=int(a.sum());U=len(a);D=128
    L=int(a[:,1:].sum());V=int(a[:,1:].any(-1).sum())
    for r in [24,32,40,48,56,64,72,80,88,96,104,112,120]:
        yield 'ind',0,r,r
        for mode in ['shared','joint','late']:
            p=0 if mode=='joint' else r//4
            i,j=(L,V) if mode=='late' else (A,U)
            s=int(i*(r-p)*(T+D)/(j*T+i*D))
            if s<= (384 if mode=='late' else 512):yield mode,s,p,r
        for mode in ['delta','mean']:
            cnt=A-int(a[:,3].sum()) if mode=='delta' else A
            p=int((A*r*(T+D)-U*D*T)/(cnt*(T+D)))
            if 0<p<128:yield mode,128,p,r
