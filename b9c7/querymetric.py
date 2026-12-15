from isocontrol import *
def queries(m,x,L=32):
    v=[]
    h=[l.self_attn.q_proj.register_forward_hook(lambda mod,a,o:v.append(o[:,-L:].clone())) for l in m.model.layers]
    z=fwd(m,x)
    for it in h:it.remove()
    n=x.shape[1];b=len(x)
    q=torch.stack(v).reshape(4,24,b,L,16,128).permute(1,2,4,0,3,5)
    c,s=m.model.rotary_emb(q,torch.arange(n-L,n,device=q.device)[None])
    qp=q*c+torch.cat([-q[...,64:],q[...,:64]],-1)*s
    return qp,z.logits[:,-1].argmax(-1)
def latent(t,ws,q2):
    x=[t[k][:,:,8:-87] for k in 'kv']
    z=[bf((u*w).sum(1,keepdim=True))*w for u,w in zip(x,ws)]
    dk,dv=[(u-a).square() for u,a in zip(x,z)]
    dv=dv.mean(-1)*100
    return x,z,dv,(dk*q2).sum(-1)+dv
def masks(x,z,dv,risk,q,label):
    k=x[0];a=z[0]
    def soft(log):return log.softmax(-1)
    def metric(q):
        s=(q@k.mT)/128**.5
        v=(q@a.mT)/128**.5
        g=soft(s);h=soft(v)
        imp=g.mean(2)
        unsigned=(.5*(g+h)*dv[:, :,None].sqrt()+(g-h).abs()).mean(2)
        raw=(torch.maximum(s,v).clamp_max(60).exp()*((s-v).square()+dv[:,:,None]).sqrt()).mean(2)
        return imp.amax(1),unsigned.amax(1),raw.amax(1)
    yield 'diag',risk.amax(1)
    for win in [1,4,16,32]:
        u=q[:,:,-win:]
        for name,f in zip(['mass','bound','cheap'],metric(u)):
            yield f'{name}_{win}',f
        p=u.mean(2,keepdim=True)
        if win>1:
            for name,f in zip(['mass','bound','cheap'],metric(p)):
                yield f'avg_{name}_{win}',f
        if win in (4,16):
            flat=u.flatten(2);g=flat@flat.mT
            e,V=eig(g)
            neg=u.clone()
            for j in range(4):neg[:,j]=u[:,j].roll(j,1)
            ng=neg.flatten(2);eg,_=eig(ng@ng.mT)
            record('queryrank',label=label,win=win,aligned=float((e[:,0]/e.sum(-1)).mean()),shift=float((eg[:,0]/eg.sum(-1)).mean()))
            for r in [1,2]:
                b=V[:,:,:r];xq=(b@(b.mT@flat)).view_as(u)
                yield f'pass{r}_{win}',metric(xq)[1]
            joint=u.permute(0,2,1,3).flatten(2)
            v=eig(joint@joint.mT)[1][...,:2]
            proj=(v@(v.mT@joint)).unflatten(-1,(4,128)).transpose(1,2)
            yield f'time2_{win}',metric(proj)[1]
            yield f'wrong_{win}',metric(u.view(24,2,4,win,128).flip(1).reshape_as(u))[1]
def query_screen(label,t,fitvals,q,other):
    _,ws,q2=fitvals
    x,z,dv,risk=latent(t,ws,q2)
    T=x[0].size(2)
    def emit(name,score):
        count=round(T*.125/16)*16
        ix=score.topk(count).indices
        mk=torch.zeros_like(score,dtype=torch.bool).scatter_(1,ix,True)[:,None,:,None]
        def re(k,u,a):
            ref=t[k]
            return torch.cat([ref[:,:,:8],torch.where(mk,u,a),ref[:,:,-87:]],2)
        err,den=metrics(t,*[re(k,u,a) for k,u,a in zip('kv',x,z)])
        record('mask',label=label,mode=name,n=t['n'],err=float(err.sum()),den=float(den.sum()),per=err.sum(0).tolist(),perden=den.sum(0).tolist())
        return float((err.sum()/den.sum()).sqrt())
    brief={}
    for name,s in masks(x,z,dv,risk,q,label):
        brief[name]=round(emit(name,s),5)
    for name,s in masks(x,z,dv,risk,other,label+'neg'):
        if name in ['bound_16','bound_1','cheap_16','pass1_16','avg_cheap_16','mass_16']:
            brief['other_'+name]=round(emit('other_'+name,s),5)
    for name,s in masks(x,z,dv,risk,t['q'],label+'oracle'):
        if name in ['bound_16','mass_16','bound_1']:brief['oracle_'+name]=round(emit('oracle_'+name,s),5)
    print(label,sorted(brief.items(),key=lambda z:z[1])[:5],brief['diag'])
    return brief['bound_16']
