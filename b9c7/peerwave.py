from transfer import *

class PeerWave:
    """Same-position siblings on a shared history, native prompt and per-depth cache."""
    def __init__(self,net,w,shared,stages=None):
        self.net=net;self.n=n=net.n
        self.tiny=net.name=='tiny'
        self.stages=S=stages or (3 if self.tiny else 4)
        self.w=w;self.shared=shared
        assert net.stages%S==0 and w in [1,2]
        self.inner=net.stages//S;self.L=L=self.inner*net.depth
        self.m=m=net.m.model if self.tiny else net.m
        self.H=H=4 if self.tiny else 8
        self.vocab=V=m.cfg.vocab_size
        def alloc(*sz,dtype=torch.float):return torch.zeros(sz,device='cuda',dtype=dtype)
        def ints(*sz):return alloc(*sz,dtype=torch.long)
        self.kv=alloc(2,L,S,H,n+40,64)
        self.alt=alloc(2,L,S,H,32,64)
        self.place=ints(34);self.pos=ints(S).fill_(-1);self.pos[0].zero_()
        self.tok=ints(S,w);self.h=alloc(S-1,w,64*H)
        self.ids=ints(1,33);self.log=alloc(1,33,V)
        self.teach=ints(33).fill_(-1);self.bad=ints(1).fill_(-1)
        self.done=ints(1);self.swaps=ints(1)
        self.step=torch.arange(S,device='cuda')
        self.rows=torch.arange(w,device='cuda')
        self.col=torch.arange(n+40,device='cuda')
        self.cos,self.sin=(m._ensure_rope if self.tiny else m.rope)(n+32,self.tok.device,torch.float32)
        self.kv_before=torch.cuda.Event(enable_timing=True)
    def reset(self,x,labels=None,bad=-1):
        m=self.m;L=self.L
        fn=F.scaled_dot_product_attention;it=0
        def copy(q,k,v,*args,**kw):
            nonlocal it
            self.kv[0,it%L,it//L,:,:self.n].copy_(k[0])
            self.kv[1,it%L,it//L,:,:self.n].copy_(v[0])
            it+=1
            return fn(q,k,v,*args,**kw)
        F.scaled_dot_product_attention=copy
        try:z=self.net(x)[:,-1]
        finally:F.scaled_dot_product_attention=fn
        assert it==self.stages*L
        self.kv_before.record()
        if self.tiny:self.place[:1].copy_(m._place_ids(x)[0,-1:])
        self.pos.fill_(-1);self.pos[0].zero_();self.done.zero_();self.swaps.zero_()
        self.h.zero_();self.tok.zero_();self.teach.fill_(-1);self.bad.fill_(bad)
        self.log[:,0].copy_(z);self.ids[:,0].copy_(z.argmax(-1))
        if labels is not None:self.teach[:32].copy_(labels[0])
        self.tok[0].copy_(self.ids[:,0] if labels is None else labels[0,:1])
    def attention(self,i,q,k,v,loc,mask,c,s):
        S,W,H,n=self.stages,self.w,self.H,self.n
        def rot(x):
            if self.tiny:
                u,v=x[...,::2],x[...,1::2]
                return torch.stack([u*c-v*s,u*s+v*c],-1).flatten(-2)
            a,b=x.chunk(2,-1)
            return x*c+torch.cat([-b,a],-1)*s
        q=rot(q.transpose(1,2)).reshape(1,S*H,W,64)
        k=rot(k.transpose(1,2)).repeat_interleave(H//2,1)
        v=v.transpose(1,2).repeat_interleave(H//2,1)
        K,V=self.kv[:,i].unbind(0)
        K[self.step,:,n+loc]=k[:,:,0];V[self.step,:,n+loc]=v[:,:,0]
        if W==2:
            self.alt[0,i,self.step,:,loc]=k[:,:,1]
            self.alt[1,i,self.step,:,loc]=v[:,:,1]
        K[:,:,n+32:n+32+W].copy_(k);V[:,:,n+32:n+32+W].copy_(v)
        K=K.reshape(1,S*H,n+40,64);V=V.reshape(1,S*H,n+40,64)
        if self.shared:
            out=F.scaled_dot_product_attention(q,K,V,attn_mask=mask)
        else:
            out=F.scaled_dot_product_attention(q.transpose(0,2),K.expand(W,-1,-1,-1),V.expand(W,-1,-1,-1),attn_mask=mask.transpose(0,2)).transpose(0,2)
        return out.reshape(S,H,W,64).transpose(1,2).reshape(S,W,H*64)
    def tick(self):
        m=self.m;n=self.n;S=self.stages;W=self.w;H=self.H;tok=self.tok
        p=self.pos;good=p>=0;loc=torch.where(good,p,31)
        c=self.cos[n+loc,None,None,:];s=self.sin[n+loc,None,None,:]
        visible=(self.col<n+loc[:,None,None])|(self.col==n+32+self.rows[:,None])
        mask=torch.where(visible[:,None].expand(S,H,W,n+40),0.,-torch.inf).reshape(1,S*H,W,n+40)
        hd=lambda u:u.view(S,W,-1,64)
        if self.tiny:
            places=torch.where((tok>=m.cfg.digit_lo)&(tok<=m.cfg.digit_hi),(self.place[loc,None]+1).clamp_max(m.cfg.place_vocab-1),0)
            self.place[loc[:1]+1]=places[:1,0]
            e=m.embed_up(m.embed(tok))+m.place(places)
            h=torch.cat([e[:1],self.h])+m.loop_emb.weight[:S,None,:]
            h[1:].add_(m.reinject_norm*e[1:])
            for j,l in enumerate(m.blocks):
                q,k,v=l.attn.qkv(l.attn_norm(h)).split([256,128,128],-1)
                y=self.attention(j,hd(q),hd(k),hd(v),loc,mask,c,s)
                h=h+l.attn.out_proj(y)
                h=h+l.ffn(l.ffn_norm(h))
            logits=m.lm_head(m.head_down(m.final_norm(h)))
        else:
            e=m.embed_norm(m.embed_tokens(tok));h=torch.cat([e[:1],self.h])
            for a in range(self.inner):
                t=self.step*self.inner+a
                dc=m.drope_cos[t,None,:];ds=m.drope_sin[t,None,:]
                def depth(v,sn):
                    u1,u2=v[...,:m.d_rot].chunk(2,-1)
                    return torch.cat([u1*dc-u2*sn,u1*sn+u2*dc,v[...,m.d_rot:]],-1)
                x=h/h.pow(2).mean(-1,keepdim=True).add(1e-8).sqrt()+m.inject_alpha*e
                start=x=depth(x,ds)
                for j,l in enumerate(m.core):
                    u=l.input_layernorm(x);att=l.self_attn
                    q=att.q_norm(hd(att.q_proj(u)));k=att.k_norm(hd(att.k_proj(u)))
                    y=self.attention(2*a+j,q,k,hd(att.v_proj(u)),loc,mask,c,s)
                    x=x+att.o_proj(y);x=x+l.mlp(l.post_attention_layernorm(x))
                h=h+depth(x-start,-ds)
            logits=m.head(h)
        draft=logits.argmax(-1);dest=loc[-1:]+1
        self.ids[0,dest]=draft[-1:,0];self.log[0,dest]=logits[-1:,0]
        self.done.add_(good[-1:])
        forced=self.teach[loc+1]
        draft=torch.where(forced[:,None]>=0,forced[:,None],draft)
        same=((p[:,None]+1==p[None])&(draft[:,None,0]==tok[None,:,0])).any(1)
        pick=torch.where(good&~same,self.step,-1).amax(0,keepdim=True)
        sel=pick.clamp_min(0);j=p[sel]+1
        if W==2:
            match=good&(p==j)&(pick>=0)&(tok[:,1]==draft[sel,0])
            source=torch.where(match,self.step,-1).amax(0,keepdim=True)
            promote=source>=0;level=torch.where(promote,source,sel)
            chosen=promote.long()
            self.swaps.add_(chosen)
            swap=(promote&(self.step<=level))[None,None,:,None,None]
            main=self.kv[:,:,:,:,n+j].squeeze(-2)
            other=self.alt[:,:,:,:,j].squeeze(-2)
            self.kv[:,:,:,:,n+j]=torch.where(swap,other,main).unsqueeze(-2)
            self.alt[:,:,:,:,j]=torch.where(swap,main,other).unsqueeze(-2)
            if self.tiny:
                self.place[j+1]=torch.where(promote,places[level,1],self.place[j+1])
            switch=promote&(self.step[:-1]==level)
            self.h.copy_(torch.where(switch[:,None,None],h[:-1].flip(1),h[:-1]))
            tok[1:].copy_(torch.where(switch[:,None],tok[:-1].flip(1),tok[:-1]))
            row=logits[level,chosen]
            first=draft[level,chosen]
            row.scatter_(1,first[:,None],-torch.inf)
            cols=torch.cat([first,row.argmax(1)])
            nxt=j+chosen
        else:
            level=sel;nxt=j;cols=draft[sel,0]
            self.h.copy_(h[:-1]);tok[1:].copy_(tok[:-1].clone())
        tok[0].copy_(torch.where(self.bad>=0,(self.bad+self.rows)%self.vocab,cols))
        self.bad.fill_(-1)
        p[1:].copy_(torch.where(self.step[:-1]>=level,p[:-1],-1))
        p[:1].copy_(torch.where((pick>=0)&(nxt<31),nxt,-1))
        return self.done
    def capture(self):
        for i in range(3):self.tick()
        sync()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.tick()
    def __call__(self,x,labels=None,bad=-1):
        self.reset(x,labels,bad);pref.record()
        for i in range(self.stages*31):
            self.graph.replay()
            if self.done.item()==31:break
        else:raise RuntimeError('did not finish')
        self.ticks=i+1
        return self.ids[:,:32].cpu(),self.kv,self.log[:,:32]
    def audit(self,ids,logits,att):
        out=dict(bad=int((self.ids[:,:32].cpu()!=ids).sum()),logit_bad=int((self.log[:,:32].view(torch.int32)!=logits.view(torch.int32)).sum()),
                 maxerr=float((self.log[:,:32]-logits).abs().max()),swaps=int(self.swaps),ticks=self.ticks)
        if att:
            u=self.kv[...,:self.n+31,:]
            v=torch.stack([torch.stack(row[1:3]) for row in att]).reshape(self.stages,self.L,2,self.H,self.n+31,64).permute(2,1,0,3,4,5)
            out.update(kv_bad=int((u.view(torch.int32)!=v.view(torch.int32)).sum()),kv_maxerr=float((u-v).abs().max()),
                       kv_total=v.numel(),kv_l2=float(torch.linalg.vector_norm(u-v)/torch.linalg.vector_norm(v)))
        return out
