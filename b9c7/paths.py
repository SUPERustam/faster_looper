from quality import *
from diagpanel import Diagonal
from localpanel import Local
class Serial(Fast):
    # One graph replay computes exactly the four dependent passes of a token.
    def tick(self):
        m=self.m;b=self.b;idx=self.done
        loc=idx+self.n
        lens=(loc+1).int()
        x=m.model.embed_tokens(self.tokens[0])
        c=self.cos[idx][:,None,:];s=self.sin[idx][:,None,:]
        def rot(v):return v*c+torch.cat([-v[...,64:],v[...,:64]],-1)*s
        for p in range(4):
            for j,l in enumerate(m.model.layers):
                qkv,gu=self.ws[j]
                q,k,v=F.linear(self.norm(l.input_layernorm,x),qkv).view(b,3,16,128).unbind(1)
                K,V=self.kv[:,j,p].unbind(0)
                K[self.r,loc]=rot(k)
                V[self.r,loc]=v
                y=flash_attn_with_kvcache(rot(q)[:,None],K,V,cache_seqlens=lens,num_splits=self.sp).view(b,2048)
                x=x+self.norm(l.input_layernorm_2,F.linear(y,l.self_attn.o_proj.weight))
                g,u=F.linear(self.norm(l.post_attention_layernorm,x),gu).chunk(2,-1)
                x=x+self.norm(l.post_attention_layernorm_2,F.linear(F.silu(g)*u,l.mlp.down_proj.weight))
            x=self.norm(m.model.norm,x)
        logits=F.linear(x,m.lm_head.weight)
        draft=logits.argmax(-1)
        self.done.add_(1)
        self.ids[self.r,self.done]=draft;self.log[self.r,self.done]=logits
        forced=self.teach[self.r,self.done]
        self.tokens[0].copy_(torch.where(forced>=0,forced,draft))
        return self.done.min()
    def __call__(self,x,force=False):
        assert not force
        self.reset(x,False);pref.record()
        for _ in range(31):self.graph.replay()
        self.ticks=31
        return self.ids[:,:32].cpu(),self.kv,self.log[:,:32]
def build(m,b,n,mode):
    if mode.startswith(('joint','duplicatejoint')):
        from joint import Joint
        a=Joint(m,b,n,mode)
    elif mode in ('group2','tuned2','retuned2'):
        from columns import Lt,Grouped,clib
        assert b==4 and n==512
        plan=idx=None
        if mode!='group2':
            assert clib.ltversion()==120804
            plan=Lt(32)
            wanted=dict(id=66,tile=16,split=4,scheme=2,swizzle=0,option=1,stages=35,shape=-1,cluster=-1)
            candidates=[i for i in range(plan.n) if all(plan.attrs(i)[k]==v for k,v in wanted.items())]
            idx=151 if 151 in candidates else candidates[0]
            record('policy',b=b,n=n,mode=mode,algorithm=plan.attrs(idx),idx=idx,version=clib.ltversion())
        a=Grouped(m,b,n,2,mode!='retuned2',plan,idx)
    elif mode.startswith(('thin','redo')):
        from ordered import Ordered
        a=Ordered(m,b,n,int(mode[-1]),mode.startswith('thin'),-1)
    elif mode.startswith(('control','reduce','repeat','layout')):
        from ordered import ControlledSolo,Ordered
        if mode=='control':a=ControlledSolo(m,b,n)
        else:a=Ordered(m,b,n,int(mode[-1]),not mode.startswith('repeat'),not mode.startswith('layout'))
    elif mode.startswith(('crew','rep')):
        from crew import Crew
        a=Crew(m,b,n,int(mode[-1]),mode.startswith('crew'))
    elif mode in ['siblings','duplicate','wide','wide_dup','solo']:
        from branch import Branch,Wide,Solo
        if mode=='solo':a=Solo(m,b,n)
        else:a=(Wide if mode.startswith('wide') else Branch)(m,b,n,share=mode in ['siblings','wide'])
    elif mode=='serial':a=Serial(m,b,n)
    elif mode in ['pair','mean','anchor','last','rank']:a=Diagonal(m,b,n,mode,0 if mode=='last' else .125)
    elif mode.startswith('local'):
        _,kind,rule=mode.split('_')
        a=Local(m,b,n,kind,rule)
    elif mode=='paired25':a=Diagonal(m,b,n,'pair',.25)
    else:return candidate(m,b,n,mode)
    a.capture();sync()
    return a
def force_audit(a,x,ref):
    a.override.copy_((ref[0][:,1].cuda()+1)%49152)
    a(x,True)
    result=a.audit(*ref)
    a.override.fill_(-1)
    return result
def activity(a,x):
    a.reset(x,False)
    slots=[]
    for i in range(124):
        slots.append(a.p.clone())
        a.graph.replay()
        if a.signal.item()==31:break
    hist=torch.stack(slots)
    assert (hist[:,3]>=0).sum()==31*a.b
    return hist.cpu()

def force_exchange(a,x,ref):
    a.force_second.copy_(ref[0][:,1].cuda())
    result=force_audit(a,x,ref)
    a.force_second.fill_(-1)
    assert min(result['first_promotions'])>=1
    return result
