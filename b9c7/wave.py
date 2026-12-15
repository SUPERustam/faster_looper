from common import *
class Wave:
    def __init__(self,m,b,n,split=False):
        self.m=m;self.n=n;self.b=b;self.split=split
        self.ws=[]
        for l in m.model.layers:
            a=l.self_attn;u=l.mlp
            self.ws.append((torch.cat([a.q_proj.weight,a.k_proj.weight,a.v_proj.weight]),torch.cat([u.gate_proj.weight,u.up_proj.weight])))
        self.kv=torch.zeros((2,24,4,b,16,n+32,128),dtype=m.dtype,device='cuda')
        def alloc(*shape,dtype=torch.long):return torch.zeros(*shape,dtype=dtype,device='cuda')
        self.p=alloc(4,b);self.tokens=alloc(4,b);self.h=alloc(3,b,2048,dtype=m.dtype)
        self.ids=alloc(b,33);self.log=alloc(b,33,49152,dtype=m.dtype)
        self.recover=alloc(1,dtype=torch.bool);self.done=alloc(b)
        self.r=torch.arange(b,device='cuda');self.col=torch.arange(n+32,device='cuda')
        self.depth=torch.arange(4,device='cuda')[:,None]
        self.cos,self.sin=[z[0] for z in m.model.rotary_emb(self.h,torch.arange(n,n+32,device='cuda')[None])]
    def reset(self,x,force):
        z=fwd(self.m,x)
        for i,arr in enumerate([z.past_key_values.key_cache,z.past_key_values.value_cache]):
            for k,t in enumerate(arr):self.kv[i,k%24,k//24,:,:,:self.n].copy_(t)
        self.p.fill_(-1);self.p[0].zero_();self.done.zero_()
        self.tokens.zero_();self.h.zero_()
        self.ids[:,0]=self.tokens[0]=z.logits[:,-1].argmax(-1)
        self.log[:,0]=z.logits[:,-1]
        self.recover.fill_(force)
    def linear(self,x,w):
        if self.split:return torch.stack([F.linear(v,w) for v in x])
        return F.linear(x,w)
    def tick(self):
        b=self.b;m=self.m;n=self.n
        p=self.p;tok=self.tokens
        x=torch.cat([m.model.embed_tokens(tok[:1]),self.h])
        good=p>=0;loc=torch.where(good,p,31)
        mask=self.col[None,None,:]<=(n+loc[:,:,None])
        mask=torch.zeros_like(mask,dtype=x.dtype).masked_fill_(~mask,-float('inf'))[:,:,None,None,:]
        c=self.cos[loc][:,:,None,:];s=self.sin[loc][:,:,None,:]
        ix=(loc+n)[:,:,None,None,None].expand(4,b,16,1,128)
        def rot(v):return v*c+torch.cat([-v[...,64:],v[...,:64]],-1)*s
        for j,l in enumerate(m.model.layers):
            qkv,gu=self.ws[j]
            q,k,v=self.linear(l.input_layernorm(x),qkv).view(4,b,3,16,128).unbind(2)
            q=rot(q).unsqueeze(-2)
            K,V=self.kv[:,j].unbind(0)
            K.scatter_(3,ix,rot(k).unsqueeze(-2));V.scatter_(3,ix,v.unsqueeze(-2))
            y=torch.stack([F.scaled_dot_product_attention(q[i],K[i],V[i],attn_mask=mask[i]) for i in range(4)]).view(4,b,2048)
            x=x+l.input_layernorm_2(self.linear(y,l.self_attn.o_proj.weight))
            g,u=self.linear(l.post_attention_layernorm(x),gu).chunk(2,-1)
            x=x+l.post_attention_layernorm_2(self.linear(F.silu(g)*u,l.mlp.down_proj.weight))
        h=m.model.norm(x)
        logits=self.linear(h,m.lm_head.weight)
        draft=logits.argmax(-1)
        draft[0].add_(self.recover.long()).remainder_(49152);self.recover.zero_()
        dest=loc[3]+1
        self.ids[self.r,dest]=draft[3];self.log[self.r,dest]=logits[3]
        self.done.add_(good[3])
        # Each valid child is exactly one token younger. Replace the first wrong
        # edge, leaving its ancestor in the pipeline for the next depth.
        match=(((p[:,None,:]+1)==p[None,:,:]) & (draft[:,None,:]==tok[None,:,:])).any(1)
        pick=torch.where(good & ~match,self.depth,-1).amax(0)
        sel=pick.clamp_min(0)
        nxt=p[sel,self.r]+1
        self.h.copy_(h[:3])
        tok[1:].copy_(tok[:3].clone());tok[0].copy_(draft[sel,self.r])
        p[1:].copy_(torch.where(self.depth[:3]>=pick,p[:3],-1))
        p[0].copy_(torch.where((pick>=0)&(nxt<31),nxt,-1))
        return self.done.min()
    def capture(self):
        self.graph=torch.cuda.CUDAGraph()
        for _ in range(3):self.tick()
        sync()
        with torch.cuda.graph(self.graph):
            self.signal=self.tick()
    def __call__(self,x,force=False):
        self.reset(x,force);pref.record()
        for i in range(124):
            self.graph.replay()
            if self.signal.item()==31:break
        else:
            assert self.signal.item()==31
        self.ticks=i+1
        return self.ids[:,:32].cpu(),self.kv,self.log[:,:32]
    def audit(self,ids,c,logs):
        mism=[]
        for i,arr in enumerate([c.key_cache,c.value_cache]):
            mism.append(torch.stack([(self.kv[i,k%24,k//24,:,:,:t.shape[2]]!=t).sum() for k,t in enumerate(arr)]))
        diff=torch.stack(mism)
        delta=self.log[:,:32].float()-torch.stack(logs,1).float()
        return dict(ticks=self.ticks,ids_bad=int((self.ids[:,:32].cpu()!=ids).sum()),logit_bad=int((delta!=0).sum()),maxerr=float(delta.abs().max()),kv_bad=int(diff.sum()),first_kv=diff.sum(0).nonzero().flatten().tolist()[:6])
