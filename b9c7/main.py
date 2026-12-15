from common import *
worker=int(sys.argv[1])
def log(**kw):
    record('screen'+str(worker),**kw);print(worker,kw)
@torch.inference_mode()
def run():
    t=torch.load(base/'native/trace.pt',map_location='cpu',weights_only=True)
    js=[0,5,11,17,22,23]
    if worker==2:
        m=load()
        # Last query, post-RoPE K. Relative rotations preserve norms.
        c,s=m.model.rotary_emb(t['h'][0].cuda(),torch.arange(512,device='cuda')[None])
        for j in js:
            k=t[f'{j}_k'].cuda().float()
            q=t[f'{j}_q'].cuda().view(4,2,512,16,128).transpose(2,3)[:,:,:,-1]
            q=(q*c[:,-1:]+torch.cat([-q[...,64:],q[...,:64]],-1)*s[:,-1:]).float()
            z=(q[...,None,:]*k).sum(-1)/128**.5
            old=z[2]
            dq=q[3]-q[2];dk=k[3]-k[2]
            bound=old+(dq.norm(dim=-1)[...,None]*k[2].norm(dim=-1)+q[3].norm(dim=-1)[...,None]*dk.norm(dim=-1))/128**.5
            tiles=k[3].unflatten(-2,(16,32));ctr=tiles.mean(-2)
            radius=(tiles-ctr[...,None,:]).norm(dim=-1).amax(-1)
            ball=((ctr*q[3,...,None,:]).sum(-1)+radius*q[3].norm(dim=-1)[...,None])/128**.5
            exact=z[3].unflatten(-1,(16,32)).logsumexp(-1)
            for name,g in [('prior',bound.unflatten(-1,(16,32)).logsumexp(-1)),('ball',ball+math.log(32)),('oracle',exact)]:
                rel=g-z[3].logsumexp(-1,keepdim=True)
                log(j=j,method=name,skip1e4=float((rel<math.log(1e-4/16)).float().mean()),skip1e12=float((rel<math.log(1e-12/16)).float().mean()),slack=float((g-exact).mean()))
    if worker==0:
        m=load()
        for b in [1,4]:
            for n in [2,3,4,8]:
                for kind in ['down','head','o']:
                    cnt=torch.zeros(2,dtype=torch.long,device='cuda')
                    for j in js:
                        layer=m.model.layers[j]
                        w={'head':m.lm_head,'down':layer.mlp.down_proj,'o':layer.self_attn.o_proj}[kind]
                        if kind=='head':x=t['h']
                        elif kind=='down':x=F.silu(t[f'{j}_gate'].cuda())*t[f'{j}_up'].cuda()
                        else:x=t[f'{j}_x']
                        x=x.cuda().flatten(0,2)
                        for off in range(0,1024,64):
                            y=x[off:off+b*n]
                            a=w(y);z=torch.cat([w(v) for v in y.split(b)])
                            cnt[0]+=(a!=z).sum();cnt[1]+=a.numel()
                    log(b=b,n=n,kind=kind,cnt=cnt.tolist())
    if worker in [1,3]:
        b=1 if worker==1 else 4
        for n in [512,8192]:
            for mode in ['aligned','masked','grouped','shift']:
                cnt=torch.zeros(3,dtype=torch.long,device='cuda')
                for j in js:
                    k,v=[t[f'{j}_{name}'].cuda().reshape(8,16,512,128).repeat(1,1,n//512+1,1) for name in ['k','v']]
                    q=t[f'{j}_q'].cuda().reshape(8,512,16,128).transpose(1,2)
                    for step in [1,2,7,15,23,31]:
                        end=n+step
                        a=q[:b,:,step:step+1].contiguous()
                        kk=k[:b,:,:end].contiguous();vv=v[:b,:,:end].contiguous()
                        f=F.scaled_dot_product_attention
                        y=f(a,kk,vv)
                        if mode=='aligned':z=f(a,k[:b,:,:end],v[:b,:,:end])
                        if mode=='masked':z=f(a,k[:b,:,:n+32],v[:b,:,:n+32],attn_mask=(torch.arange(n+32,device='cuda')<end)[None,None,None,:])
                        if mode=='grouped':z=f(q[:2*b,:,step:step+1].contiguous(),k[:2*b,:,:end].contiguous(),v[:2*b,:,:end].contiguous())[:b]
                        if mode=='shift':
                            p=32-step
                            z=f(a,F.pad(kk,(0,0,p,0)),F.pad(vv,(0,0,p,0)),attn_mask=(torch.arange(n+32,device='cuda')>=p)[None,None,None,:])
                        cnt[0]+=(z!=y).sum();cnt[1]+=z.numel();cnt[2]+=((y-z).abs().amax()>0).long()
                log(b=b,n=n,mode=mode,cnt=cnt.tolist())
    print('finished',worker)
run()
