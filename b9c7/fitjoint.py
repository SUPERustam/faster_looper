from common import *
def subblocks(c):
    return torch.stack([c[:,128*i:128*i+128,128*i:128*i+128] for i in range(4)],1)
def diag(v):
    # v H,4,128,p -> H,512,4p
    return (v[:,:,:,None,:]*torch.eye(4,device='cuda')[None,:,None,:,None]).flatten(1,2).flatten(2,3)
def make(c,u,e,r,p):
    U=u[:,:,:r].contiguous()
    if not p:return U,U
    sub=c-(U.double()*e[:,None,:r])@U.double().mT
    D=diag(torch.linalg.eigh(subblocks(sub))[1][...,-p:].flip(-1).float())
    E=D-U@(U.mT@D) if r else D
    return torch.cat([U,E],2),torch.cat([U,D],2)
pairs=[(48,0),(48,4),(64,0),(0,16),(80,4),(96,0),(0,24)]
def collect(m,d):
    T=8192-64
    g=torch.zeros((2,24,16,512,512),dtype=torch.float64,device='cuda')
    mu=torch.zeros((2,24,16,512),dtype=torch.float64,device='cuda')
    for it in range(4):
        inp,starts=prompts(d,1,8192,it*21031+53000)
        x=inp[:,:8192].cuda()
        z=fwd(m,x);c=z.past_key_values
        for a,cache in enumerate([c.key_cache,c.value_cache]):
            for j in range(24):
                u=torch.cat([cache[j+24*i][0,:,8:8192-56] for i in range(4)],-1).float()
                avg=u.mean(1,dtype=torch.double)
                centered=u-avg[:,None].float()
                g[a,j].add_((centered.mT@centered).double()/T+avg[:,:,None]*avg[:,None,:])
                mu[a,j].add_(avg)
        del c,z,cache
        sync();record('calibration',j=it,start=starts,n=T)
        report(step=it+1,of=4)
    mu*=.25;g*=.25
    g.sub_(mu[...,None]*mu[...,None,:])
    return g,mu
def solve(g,mu):
    saved={k:[] for k in pairs}
    prior=torch.load(base/'factors'/'factors0.pt',map_location='cuda',weights_only=True)
    for a in range(2):
        groups={k:[] for k in pairs}
        for j in range(24):
            c=g[a,j]
            e,u=torch.linalg.eigh(c)
            e=e.flip(-1).clamp_min(0);u=u.flip(-1).float()
            total=e.sum(-1)
            err=(c@u[:,:,:96].double()-u[:,:,:96].double()*e[:,None,:96]).norm(dim=(-1,-2))/total
            stat=dict(axis=a,layer=j,ratio={str(r):(e[:,:r].sum(-1)/total).tolist() for r in [48,64,80,96]},max_eig_resid=float(err.max()))
            if j<6:
                heads=torch.tensor([(j*7+1)%16,(j*7+9)%16],device='cuda')
                own=u[heads,:,:80];prev=prior[a]['u'][2*j:2*j+2,:,:80]
                stat['overlap80']=((own.mT@prev).square().sum((-1,-2))/80).tolist()
            record('spectrum',**stat)
            for s,p in pairs:
                E,R=make(c,u,e,s,p)
                # Center after projection. This avoids writing a second full-width prefix.
                b=mu[a,j].float().unsqueeze(1)@E.bfloat16().float()
                groups[s,p].append(dict(encode=E.bfloat16().contiguous(),restore=R.bfloat16().contiguous(),bias=b.contiguous(),mean=mu[a,j].float()))
            report(step=a*24+j+1,of=48)
        for k,r in groups.items():
            saved[k].append({name:torch.stack([row[name] for row in r]) for name in r[0]})
    for (s,p),arr in saved.items():
        dest=out/f'f{s}p{p}.pt'
        torch.save({k:torch.stack([t[k] for t in arr]).contiguous().cpu() for k in arr[0]},dest)
        print(dest.name,dest.stat().st_size)
@torch.inference_mode()
def fit_joint():
    torch.set_float32_matmul_precision('highest')
    m=load();d=data('train')
    report(phase='calibrate',step=0,of=4)
    sync();t=clock();g,mu=collect(m,d);sync()
    t1=clock();report(phase='factor',step=0,of=48)
    solve(g,mu);sync();t2=clock()
    row=dict(calib_s=t1-t,solve_write_s=t2-t1,total_s=t2-t,peak=torch.cuda.max_memory_allocated()/1e9)
    print(row);record('cost',**row);report(step=48,of=48,m={'setup_s':row['total_s']})
