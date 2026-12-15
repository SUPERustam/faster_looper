from common import *
@torch.inference_mode()
def diagonal_fit():
    report(phase='calibrate',step=0,of=4)
    torch.manual_seed(7)
    m=load();d=data('train')
    g=torch.zeros(2,24,16,4,4,device='cuda',dtype=torch.float64)
    gp=torch.zeros(2,24,16,128,4,4,device="cuda",dtype=torch.float64)
    q2=torch.zeros(24,16,4,128,device='cuda')
    start=clock()
    q=[]
    def hook(mod,a,y):
        if y.shape[1]==1:q.append(y)
    for l in m.model.layers:l.self_attn.q_proj.register_forward_hook(hook)
    n=8192
    for j in range(4):
        x=prompts(d,1,n,j*21031+53000)[0][:,:n].cuda()
        q.clear()
        seq,c,_=native(m,x)
        a=torch.cat(q,0).view(31,4,24,16,128).permute(2,3,1,0,4)
        co,si=m.model.rotary_emb(a,torch.arange(n,n+31,device='cuda')[None])
        q2+=(a*co+torch.cat([-a[...,64:],a[...,:64]],-1)*si).float().square().mean(-2)/512
        for axis,cache in enumerate([c.key_cache,c.value_cache]):
            for k in range(24):
                t=torch.stack([cache[k+i*24][0,:,8:n-56] for i in range(4)],1).float()
                flat=t.flatten(2)
                g[axis,k]+=flat@flat.mT
                xt=t.permute(0,3,1,2).contiguous()
                gp[axis,k]+=xt@xt.mT
        del c,cache
        report(step=j+1)
    gp[0]+=gp[0].roll(64,2)
    a=gp.float().flatten(0,2)
    u=torch.ones_like(a[...,0:1])*.5
    for _ in range(32):u=F.normalize(a@u,dim=-2)
    ev=a@u
    r=((ev-u*(ev*u).sum(-2,keepdim=True)).norm(dim=-2)/a.norm(dim=(-1,-2))[:, :, None].clamp_min(1.e-12))
    w=u.squeeze(-1).unflatten(0,(2,24,16)).permute(1,0,2,4,3).contiguous()
    sig=float(r.mean())
    sync()
    print('fit_s',clock()-start,'mean eigen residual',sig,'max',float(r.max()))
    torch.save(dict(w=w,g=gp,q2=q2),out/'full.pt')
    record('diag',fit_s=clock()-start,resid=sig,max_resid=float(r.max()))
    return m
