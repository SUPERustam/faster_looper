from common import *
worker=int(sys.argv[1])
# Two fixed heads per layer sampled before observing outcomes
def capture(m,x):
    q=[];y=[];hooks=[]
    for l in m.model.layers:
        hooks.append(l.self_attn.q_proj.register_forward_hook(lambda mod,a,o:q.append(o)))
        hooks.append(l.self_attn.o_proj.register_forward_pre_hook(lambda mod,a:y.append(a[0])))

    gen,c,logs=native(m,x,keep=True)
    for h in hooks:h.remove()
    n=x.shape[1];t=31
    def rows(vals):
        return torch.cat(vals[96:],0).view(t,4,24,16,128).permute(2,3,1,0,4)
    q=rows(q);y=rows(y)
    co,si=m.model.rotary_emb(q,torch.arange(n,n+t,device='cuda')[None])
    q=q*co+torch.cat([-q[...,64:],q[...,:64]],-1)*si
    heads=torch.tensor([[(j*7+1)%16,(j*7+9)%16] for j in range(24)],device='cuda')
    def select(v):return v[torch.arange(24,device='cuda')[:,None],heads].flatten(0,1).contiguous()
    q=select(q);y=select(y)
    def cache(v):
        return torch.stack([torch.stack([v[j+24*i][0].index_select(0,heads[j]) for i in range(4)],1) for j in range(24)]).flatten(0,1)
    k=cache(c.key_cache);v=cache(c.value_cache)
    # Validate that the replay uses the same keys, query rotation and positions.
    mask=torch.arange(n+t,device='cuda')[None,:]<=torch.arange(n,n+t,device='cuda')[:,None]
    p=(q.float()@k.float().transpose(-2,-1)/128**.5).masked_fill(~mask,-torch.inf).softmax(-1)
    replay=p@v.float()
    err=float((replay-y).norm()/y.float().norm())
    assert err<.02,err
    return dict(q=q.cpu(),k=k.cpu(),v=v.cpu(),y=y.cpu(),heads=heads.cpu(),gen=gen,replay_err=err)
@torch.inference_mode()
def run():
    from fast import Fast
    m=load()
    for split in ['train','validation']:
        d=data(split)
        for j,(n,start) in enumerate([(8192,worker*21031+53000)] if split=='train' else [(8192,worker*32003+1000),(512,worker*32003+13000),(512,worker*32003+18000)]):
            x,s=prompts(d,1,n,start);x=x[:,:n].cuda()
            v=capture(m,x)
            a=Fast(m,1,n);a.capture();a.reset(x,False)
            slots=[]
            for _ in range(124):
                slots.append(a.p.clone())
                a.graph.replay()
                if a.signal.item()==31:break
            hist=torch.cat(slots,1).T.cpu()
            assert (hist>=0).sum()>=124 and (hist[:,3]>=0).sum()==31
            bad=int((v['gen']!=a.ids[:,:32].cpu()).sum())
            del a
            articles=np.searchsorted(d[1],[s[0],s[0]+n-1],side='right').tolist()
            label=f'{split}{worker}_{j}'
            torch.save(dict(**v,prompt=x.cpu(),slots=hist,start=s[0],articles=articles),out/(label+'.pt'))
            meta=dict(label=label,start=s[0],n=n,articles=articles,ticks=len(hist),active=(hist>=0).sum(0).tolist(),replay=v['replay_err'],bad=bad)
            for name in ['k','v']:
                u=v[name][:,:,:n].cuda().float();u=u-u.mean(2,keepdim=True)
                def align(a,b):return round(float(F.cosine_similarity(a,b,dim=-1).mean()),4)
                meta[name]=[align(u[:,i],u[:,i+1]) for i in range(3)]+[align(u[:,2],u[:,3].roll(29,1)),align(u[:,2],u[:,3].view(24,2,n,128).flip(1).flatten(0,1)),align(u[:,2],u[:,3].roll(2,0))]
            print(meta);record('index'+str(worker),**meta)
run()
