from common import *
from flash_attn import flash_attn_with_kvcache
def splits(b,n):
    # Same split eligibility as FA2 v2.8.3 for d=128, query length one.
    blocks=math.ceil(n/128)
    sms=torch.cuda.get_device_properties(0).multi_processor_count*2
    eff={}
    for i in range(1,min(128,blocks,sms)+1):
        if i>1 and math.ceil(blocks/i)==math.ceil(blocks/(i-1)):continue
        waves=b*16*i/sms
        eff[i]=waves/math.ceil(waves)
    return next(i for i,e in eff.items() if e>=.85*max(eff.values()))
class Wave:
    commit_stage=3
    guard_idle_shared=False
    track_first_pass=False
    sparse=False
    late=False
    def norm(self,module,x):
        return torch.stack([module(a) for a in x])

    def __init__(self,m,b,n,split=False):
        self.m=m;self.n=n;self.b=b;self.split=split
        self.prepared=torch.cuda.Event(enable_timing=True)
        self.sp=splits(b,n+1)
        assert all(self.sp==splits(b,n+i) for i in range(1,32))
        self.ws=[]
        for l in m.model.layers:
            a=l.self_attn;u=l.mlp
            self.ws.append((torch.cat([a.q_proj.weight,a.k_proj.weight,a.v_proj.weight]),torch.cat([u.gate_proj.weight,u.up_proj.weight])))
        self.used=getattr(self,"used",n)
        self.kv=torch.zeros((2,24,4,b,self.used+32,16,128),dtype=m.dtype,device='cuda')
        def alloc(*shape,dtype=torch.long):return torch.zeros(*shape,dtype=dtype,device='cuda')
        self.p=alloc(4,b);self.tokens=alloc(4,b);self.h=alloc(3,b,2048,dtype=m.dtype)
        self.teach=alloc(b,33).fill_(-1)
        self.ids=alloc(b,33);self.log=alloc(b,33,49152,dtype=m.dtype)
        self.recover=alloc(1,dtype=torch.bool);self.done=alloc(b)
        self.r=torch.arange(b,device='cuda');self.col=torch.arange(n+32,device='cuda')
        self.depth=torch.arange(4,device='cuda')[:,None]
        self.cos,self.sin=[z[0] for z in m.model.rotary_emb(self.h,torch.arange(n,n+32,device='cuda')[None])]
    def reset(self,x,force):
        z=fwd(self.m,x)
        self.prepared.record()
        self.pack(z.past_key_values)
        self.p.fill_(-1);self.p[0].zero_();self.done.zero_()
        self.tokens.zero_();self.h.zero_()
        self.ids[:,0]=self.tokens[0]=z.logits[:,-1].argmax(-1)
        self.tokens[0].copy_(torch.where(self.teach[:,0]>=0,self.teach[:,0],self.tokens[0]))
        self.log[:,0]=z.logits[:,-1]
        self.recover.fill_(force)
        return z
    def linear(self,x,w):
        if self.split:return torch.stack([F.linear(v,w) for v in x])
        return F.linear(x,w)
    def pack(self,cache):
        for i,arr in enumerate([cache.key_cache,cache.value_cache]):
            for k,t in enumerate(arr):self.kv[i,k%24,k//24,:,:self.n].copy_(t.transpose(1,2))
    def attention(self,j,q,K,V,lens):
        return flash_attn_with_kvcache(q,K.flatten(0,1),V.flatten(0,1),cache_seqlens=lens,num_splits=self.sp).view(4,self.b,2048)
    def tick(self):
        b=self.b;m=self.m;n=self.used
        p=self.p;tok=self.tokens
        x=torch.cat([m.model.embed_tokens(tok[:1]),self.h])
        good=(p>=0)&(self.depth<=self.commit_stage);loc=torch.where(good,p,31)
        lens=(loc+n+1).flatten().int()
        if self.sparse:lens=torch.where(good.flatten(),lens,1)
        if self.late:
            self.pos0=loc[0]+self.n
            self.l0=torch.where(good[0],self.pos0+1,1).int()
            lens[:b].fill_(1)
        if self.guard_idle_shared:
            live_common=(lens.view(4,b)[1:3]>1).any(dim=0)
            self.shared_lens=live_common.to(torch.int32).mul_(self.n-self.used-1).add_(1)
        c=self.cos[loc][:,:,None,:];s=self.sin[loc][:,:,None,:]

        def rot(v):return v*c+torch.cat([-v[...,64:],v[...,:64]],-1)*s
        for j,l in enumerate(m.model.layers):
            qkv,gu=self.ws[j]
            q,k,v=self.linear(self.norm(l.input_layernorm,x),qkv).view(4,b,3,16,128).unbind(2)
            q=rot(q).reshape(4*b,1,16,128)
            K,V=self.kv[:,j].unbind(0)
            rk=rot(k)
            if self.late:
                self.first[0,j,self.r,self.pos0]=rk[0]
                self.first[1,j,self.r,self.pos0]=v[0]
            K[self.depth,self.r,n+loc]=rk
            V[self.depth,self.r,n+loc]=v
            y=self.attention(j,q,K,V,lens)
            x=x+self.norm(l.input_layernorm_2,self.linear(y,l.self_attn.o_proj.weight))
            g,u=self.linear(self.norm(l.post_attention_layernorm,x),gu).chunk(2,-1)
            x=x+self.norm(l.post_attention_layernorm_2,self.linear(F.silu(g)*u,l.mlp.down_proj.weight))
        h=self.norm(m.model.norm,x)
        if self.track_first_pass:
            location=loc[0]
            self.first_hidden.index_copy_(0,location,h[0])
            self.first_tokens.index_copy_(0,location,tok[0])
            next_end=torch.where(location<=self.first_extent,location+1,0)
            self.first_extent.copy_(torch.where(good[0],next_end,self.first_extent))
        logits=self.linear(h,m.lm_head.weight)
        draft=logits.argmax(-1)
        draft[0].add_(self.recover.long()).remainder_(49152);self.recover.zero_()
        stage=self.commit_stage
        dest=loc[stage]+1
        self.ids[self.r,dest]=draft[stage];self.log[self.r,dest]=logits[stage]
        self.done.add_(good[stage])
        forced=self.teach[self.r,loc+1]
        draft=torch.where(forced>=0,forced,draft)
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
        if self.commit_stage<3:p[self.commit_stage+1:].fill_(-1)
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
            mism.append(torch.stack([(self.kv[i,k%24,k//24,:,:t.shape[2]]!=t.transpose(1,2)).sum() for k,t in enumerate(arr)]))
        diff=torch.stack(mism)
        delta=self.log[:,:32].float()-torch.stack(logs,1).float()
        return dict(ticks=self.ticks,ids_bad=int((self.ids[:,:32].cpu()!=ids).sum()),logit_bad=int((delta!=0).sum()),maxerr=float(delta.abs().max()),kv_bad=int(diff.sum()),first_kv=diff.sum(0).nonzero().flatten().tolist()[:6])
