from dynamics import *
@torch.inference_mode()
def run():
    report(phase='calibrate')
    m=load();t=data('train');v=data('validation')
    ts=[53000+21031*j for j in range(4)]
    vs=[3400+12347*j for j in range(12)]
    def emit(d,starts,n):
        return [(s,s+n-1,*np.searchsorted(d[1],[s,s+n-1],side='right').tolist()) for s in starts]
    record('positions',training=emit(t,ts,8192),validation=emit(v,vs,1024))
    t0=clock()
    x=sample(m,t,8192,ts);y=sample(m,v,1024,vs)
    torch.save(dict(train=x.cpu(),valid=y.cpu()),out/'states.pt')
    sync();print('traces',clock()-t0)
    x=x.float();y=y.float()
    delta=x[1:]-x[:-1];dv=y[1:]-y[:-1]
    gp=grams(x[:3],delta);gd=grams(delta[:2],delta[1:])
    gs=[grams(x[j],x[3]-x[j]) for j in range(3)]
    def sec(j):return y[j] if j==0 else y[j]+dv[j-1]*((x[3]-x[j])*delta[j-1]).sum()/delta[j-1].square().sum()
    vs0={'raw':y[:3],'secant':[sec(j) for j in range(3)],'bias':[y[i]+(x[3]-x[i]).mean(0) for i in range(3)]}
    list(assess_dyn(m,y,vs0))
    for j,g in enumerate([gp,gd]+gs):
        e=torch.linalg.eigvalsh(g[0]);record('cond',stage=j,emin=float(e[0]),emax=float(e[-1]),mean=float(e.mean()),kappa=float((e[-1]/e[0]).sqrt()))
    report(phase='audit',step=0,of=4)
    for it,rho in enumerate([.003,.1,1.,10.]):
        t0=clock()
        p,d=solve(gp,rho),solve(gd,rho)
        w=[solve(g,rho) for g in gs]
        sync();print('solve_s',clock()-t0)
        for j,c in enumerate([p,d]+w):
            record('rrr',reg=rho,g=j,fractions=[float(c[-1][:r].sum()/c[-1].sum()) for r in [16,64,256,512,1024]],fit_s=clock()-t0)
        err=[]
        for r in [16,64,256,512,1024,2048]:
            def direct(j):return y[j]+forecast(y[j],w[j],r,1)
            def poly(j):return y[j]+forecast(y[j],p,r,3-j)
            def step(j):return y[j] if j==0 else y[j]+forecast(dv[j-1],d,r,3-j)
            names={f'{name}_{rho}_{r}':[fn(j) for j in range(3)] for name,fn in [('direct',direct),('poly',poly),('diff',step)]}
            err.extend(assess_dyn(m,y,names))
        report(step=it+1,m={'depth':min(q['depth'] for q in err)})
run()
