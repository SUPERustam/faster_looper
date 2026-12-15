from panel import metrics
from common import *
def read(label):
    v=torch.load(base/'traces'/(label+'.pt'),mmap=True,weights_only=True)
    return {k:v[k].cuda().float() for k in ['q','y','k','v']}|dict(slots=v['slots'],n=v['prompt'].size(1))
def gram(x):return x.permute(0,3,1,2)@x.permute(0,3,1,2).mT
def dom(g):
    # four columns, power iteration initialized in common mode
    q=torch.ones_like(g[...,0:1])/2
    for _ in range(24):q=F.normalize(g@q,dim=-2)
    return q.squeeze(-1).transpose(1,2).unsqueeze(2)
def align(x,w):return (x*w).sum(1,keepdim=True).bfloat16().float()*w
@torch.inference_mode()
def run():
    report(phase='calibrate')
    t0=clock();cov=[];qs=[]
    for j in range(4):
        t=read(f'train{j}_0')
        cov.append(torch.stack([gram(t[n][:,:,8:-87]) for n in 'kv']))
        qs.append(t['q'])
    ck,cv=sum(cov)
    q2=torch.cat(qs,2).square().mean(2,keepdim=True)/128
    pair=lambda g:g+g.roll(64,1)
    wk=dom(pair(ck));wv=dom(cv)
    scalar=lambda g:dom(g.sum(1,keepdim=True))
    weights={'mean':(wk*.0+.5,wv*.0+.5),'scalar':(scalar(ck),scalar(cv)),'pair':(wk,wv),'free':(dom(ck),wv)}
    # Weighted SVD in query metric, condition capped before inversion.
    qscale=pair(q2[:, :,0].transpose(1,2)).sqrt().clamp_min(.01)
    weighted=dom(pair(ck)*qscale.unsqueeze(-1)*qscale.unsqueeze(-2))
    weights['weighted']=(weighted,wv)
    torch.save(dict(w=weights,q2=q2),out/'w.pt')
    sync();print('fit',clock()-t0,'dispersion',float(wk.std(-1).mean()),float(wv.std(-1).mean()))
    report(phase='audit',step=0,of=12)
    for j in range(4):
        for ix in [0,1,2]:
            label=f'validation{j}_{ix}';t=read(label)
            k,v=[t[n][:,:,8:-87] for n in 'kv']
        # Every side row and generated entry is identical to teacher
            for name,(u,w) in weights.items():
                if name=='weighted':
                    scale=qscale.transpose(1,2)[:,:,None]
                    a=align(k*scale,u)/scale
                else:a=align(k,u)
                b=align(v,w)
                dk=(k-a).square();dv=(v-b).square()
                risk=(dk*q2).sum(-1)+dv.mean(-1)*100
                count=round(k.size(2)*.125/16)*16
                for rule in ['worst','avg','angular','recent']:
                    if rule=='worst':score=risk.amax(1)
                    if rule=='avg':score=risk.mean(1)
                    if rule=='angular':score=(2-F.cosine_similarity(a,k,dim=-1)-F.cosine_similarity(b,v,dim=-1)).amax(1)
                    if rule=='recent':score=torch.arange(k.size(2),device='cuda')[None].expand(k.size(0),-1)
                    ids=score.topk(count,-1).indices
                    mk=torch.zeros_like(score,dtype=torch.bool).scatter_(1,ids,True)[:,None,:,None]
                    def rec(n,y):
                        x=t[n];return torch.cat([x[:,:,:8],torch.where(mk,x[:,:,8:-87],y),x[:,:,-87:]],2)
                    e,d=metrics(t,rec('k',a),rec('v',b))
                    record('pair',label=label,mode=name,rule=rule,n=t['n'],err=float(e.sum()),den=float(d.sum()))
                    if ix==0 and rule=='worst':print(label,name,round(float((e.sum()/d.sum()).sqrt()),4))
            report(step=j*3+ix+1,m={'relative_error':float((e.sum()/d.sum()).sqrt())})
run()
