from paths import *
import gc,collections
def native_profile(m,x):
    from torch.profiler import profile,ProfilerActivity
    z=fwd(m,x)
    tok=z.logits[:,-1].argmax(-1,keepdim=True)
    for name in ['prefill','decode']:
        sync()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False) as pr:
            a=fwd(m,x) if name=='prefill' else fwd(m,tok,z.past_key_values)
            sync()
        table=collections.defaultdict(float)
        for e in pr.events():
            if e.device_type==torch.autograd.DeviceType.CUDA:
                table[e.name]+=e.device_time_total/1000
        record('kernel',phase=name,b=len(x),n=x.size(1),total=sum(table.values()),kernel=dict(sorted(table.items(),key=lambda z:-z[1])))
        print('profile',name,round(sum(table.values()),4),[(k[:60],round(v,5)) for k,v in sorted(table.items(),key=lambda z:-z[1])[:6]])
class Omission(Fast):
    def linear(self,x,w):
        kind='head' if w.shape[0]==49152 else ('mlp' if 5632 in w.shape or w.size(0)==11264 else 'projection')
        if self.skip==kind:return self.fake[w.shape[0]]
        return super().linear(x,w)
    def attention(self,j,q,K,V,lens):
        if self.skip=='attention':return q.view(4,self.b,2048)
        return super().attention(j,q,K,V,lens)
    def norm(self,module,x):
        if self.skip=='norm':return x
        return super().norm(module,x)
    def tick(self):
        self.p.copy_(self.schedule)
        return super().tick()
def omissions(m,hist,b,n):
    # Freeze occupancy at the measured live schedule in each replay.
    schedule=hist.cuda().contiguous()
    a=Omission(m,b,n)
    a.fake={k:torch.zeros(4,b,k,device='cuda',dtype=m.dtype) for k in (2048,6144,11264,49152)}
    a.schedule=torch.zeros((4,b),device='cuda',dtype=torch.long)
    graphs={}
    for mode in ['full','attention','projection','mlp','norm','head']:
        a.skip=mode
        a.capture()
        graphs[mode]=(a.graph,a.signal)
    for r in range(4):
        for mode,(g,_) in (graphs.items() if r%2==0 else reversed(list(graphs.items()))):
            events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            events[0].record()
            for u in schedule.unbind():
                a.schedule.copy_(u);g.replay()
            events[1].record();sync()
            ms=events[0].elapsed_time(events[1])
            record('omission',b=b,n=n,mode=mode,rep=r,ms=ms,nticks=len(schedule))
    print('ablated',b,n,len(schedule))
def panel_audit(a,x):
    # Compare one step with a single softmax over the actual stored rows.
    a.reset(x,False)
    b=a.b
    lv=torch.tensor([a.used]*4*b,dtype=torch.int32,device='cuda')
    levels=[]
    for j in [0,11,23]:
        q=torch.randn((4*b,1,16,128),device='cuda',dtype=a.m.dtype)
        k,v=a.kv[:,j].unbind(0)
        live=a.attention(j,q,k,v,lv).reshape(4,b,16,128).float()
        preds=[]
        for i in range(4):
            kk=k[i,:,:a.used].transpose(1,2).float();vv=v[i,:,:a.used].transpose(1,2).float()
            ck,cv=[t.transpose(1,2).float() for t in a.c[:,j]]
            u,w=a.restore[j,:,:,i]
            qq=q.view(4,b,16,128)[i].float()[:,:,None]
            l1=qq@kk.mT
            l2=(qq*u[:,None]).bfloat16().float()@ck.mT
            prob=(torch.cat((l1,l2),-1)/128**.5).softmax(-1)
            pred=prob[...,:a.used]@vv+(prob[...,a.used:]@cv)*w[:,None]
            preds.append(pred.squeeze(2))
        pred=torch.stack(preds)
        levels.append(float((pred-live).norm()/pred.norm()))
    record('merge',n=a.n,b=b,mode=a.kind,rel=levels)
    print('merge',a.kind,levels)
    assert max(levels)<.02,levels
