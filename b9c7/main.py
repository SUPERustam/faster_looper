from common import *
worker=int(sys.argv[1])
def log(**kw):
    record('screen'+str(worker),**kw);print(worker,kw)
@torch.inference_mode()
def run():
    t=torch.load(base/'native/trace.pt',map_location='cpu',weights_only=True)
    js=[0,5,11,17,22,23]
    if worker==0:
        for j in js:
            x=t[f'{j}_x'].cuda().float().flatten(1,2)
            a,b=x[2]-x[1],x[3]-x[2]
            _,s,v=torch.linalg.svd(a,full_matrices=False)
            sb=torch.linalg.svdvals(b)
            for k in [16,64,256]:
                log(j=j,k=k,transfer=float((b@v[:k].T).square().sum()/b.square().sum()),oracle=float(sb[:k].square().sum()/sb.square().sum()),cos=float(F.cosine_similarity(a,b).mean()))
    if worker==1:
        m=load()
        h=t['h'].cuda().float().flatten(1,2)
        def pred(x):return m.lm_head(x.bfloat16()).argmax(-1)
        y=pred(h[-1,512:])
        for i in [0,1,2]:
            a,b=h[i,:512],h[-1,:512]
            x=h[i,512:]
            def test(name,z):log(i=i,method=name,agree=(pred(z)==y).float().mean().item(),err=float((z-h[-1,512:]).norm()/h[-1,512:].norm()))
            test('stale',x)
            test('mean',x+(b-a).mean(0))
            if i:
                d=a-h[i-1,:512]
                test('secant',x+(x-h[i-1,512:])*((b-a)*d).sum()/d.square().sum())
            for reg in [.001,.03,.3,1,5,20]:
                gram=a@a.T
                corr=torch.linalg.solve(gram+reg*gram.diag().mean()*torch.eye(len(a),device='cuda'),b-a)
                test('ridge'+str(reg),x+(x@a.T)@corr)
            for k in [1,8,32]:
                att,ix=F.normalize(x)@F.normalize(a).T,None
                val,ix=att.topk(k)
                test('local'+str(k),x+((b-a)[ix]*torch.softmax(val*10,-1).unsqueeze(-1)).sum(1))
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
                log(j=j,name=name,skip1e4=float((rel<math.log(1e-4/16)).float().mean()),skip1e12=float((rel<math.log(1e-12/16)).float().mean()),slack=float((g-exact).mean()))
    if worker==3:
        m=load();d=data('train');print('corrected',len(d[0]),len(d[1]))
        for typ in ['qkv','ff']:
            for n in [1,2,3,4,8,16,32,512]:
                counts=torch.zeros(3,device='cuda',dtype=torch.long)
                for j in js:
                    l=m.model.layers[j]
                    w=[p.weight for p in ([l.self_attn.q_proj,l.self_attn.k_proj,l.self_attn.v_proj] if typ=='qkv' else [l.mlp.gate_proj,l.mlp.up_proj])]
                    pack=torch.cat(w)
                    x=t[str(j)+('_x' if typ=='qkv' else '_ff')].cuda().flatten(1,2)
                    for off in range(0,512, max(n,16)):
                        p=x[:,off:off+n]
                        y=torch.stack([torch.cat([F.linear(v,u) for u in w],-1) for v in p])
                        yp=torch.stack([F.linear(v,pack) for v in p])
                        yg=torch.cat([F.linear(p.flatten(0,1),u) for u in w],-1).view_as(y)
                        counts+=torch.stack([(y!=yp).sum(),(y!=yg).sum(),y.new_tensor(y.numel(),dtype=torch.long)])
                log(typ=typ,n=n,packed_grouped_total=counts.tolist())
    print('finished',worker)
run()
