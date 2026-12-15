from common import *
@torch.inference_mode()
def run():
    report(phase='calibrate',step=0,of=4)
    torch.manual_seed(7)
    m=load();d=data('train')
    g=torch.zeros(2,24,16,4,4,device='cuda',dtype=torch.float64)
    shuffled=torch.zeros_like(g)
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
                t=torch.stack([t[:,i].roll(i*901,1) for i in range(4)],1).flatten(2)
                shuffled[axis,k]+=t@t.mT
        del c,cache
        report(step=j+1)
    z=fwd(m,x)
    print('native strides',z.past_key_values.key_cache[0].stride(),z.past_key_values.value_cache[0].stride())
    def ratios(G):
        w=torch.linalg.eigvalsh(G)
        return w[...,-1]/w.sum(-1)
    w=torch.linalg.eigh(g)[1][...,-1].float()
    w=(w*w.sum(-1,keepdim=True).sign()).contiguous()
    torch.save(dict(w=w,q2=q2,g=g,shuffled=shuffled),out/'basis.pt')
    sync();print('seconds',clock()-start)
    for i in [0,1]:
        info=dict(axis=i,spectrum=ratios(g[i]).mean().item(),shifted=ratios(shuffled[i]).mean().item(),mean=w[i].mean((0,1)).tolist())
        record('fit',**info);print(info)
run()
