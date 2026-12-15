from common import *
from safetensors.torch import load_file
from tokenizers import Tokenizer
sys.path.insert(0,'/tmp/b9c7/embim_src')
from loopedlm.config import ModelConfig
from loopedlm.model import LoopedQwen3
class Peer:
    def __init__(self,name):
        self.name=name
        if name=='tiny':
            self.repo='nkthebass/tinybrainbot-3m-loop'
            root='/tmp/b9c7/'+self.repo.split('/')[1]
            self.sha='641409c26bec0ecbee53d8d4c52edd93349eaade'
            self.tokenizer=AutoTokenizer.from_pretrained(root,trust_remote_code=True)
            self.m=AutoModelForCausalLM.from_pretrained(root,trust_remote_code=True,dtype=torch.float32).cuda().eval()
            self.n=512;self.stages=self.m.model.loops_now();self.depth=len(self.m.model.blocks)
            assert self.stages==3 and self.depth==4
        else:
            self.repo='Embim/looped-qwen3-9.4M-T32-fineweb'
            self.sha='9e07c129a9950ceb8378902650e272b3af0e6c54'
            root='/tmp/b9c7/'+self.repo.split('/')[1]
            self.tokenizer=Tokenizer.from_file(root+'/tokenizer.json')
            cfg=ModelConfig.from_dict(json.load(open(root+'/model_config.json')))
            self.m=LoopedQwen3(cfg).eval()
            sd=load_file(root+'/model.safetensors')
            sd['lm_head.weight']=sd['embed_tokens.weight']
            self.m.load_state_dict(sd,strict=True)
            self.m.cuda()
            self.n=480;self.stages=32;self.depth=len(self.m.core)
            assert cfg.n_loops==32 and self.depth==2 and cfg.max_seq_len==512
        self.root=root
        assert all(w.dtype==torch.float32 for w in self.m.parameters())
        self.articles={}
    def encode(self,text):
        if self.name=='tiny':return self.tokenizer(text,add_special_tokens=False,verbose=False)['input_ids']
        return self.tokenizer.encode(text).ids
    def dataset(self,split):
        if split in self.articles:return self.articles[split]
        rows=pq.read_table('/tmp/ouro-anchored-low-rank/data/'+split+'-00000-of-00001.parquet',columns=['text'])['text'].to_pylist()
        articles=[]
        for line in rows:
            s=line.strip()
            if s.startswith('= ') and not s.startswith('= =') and s.endswith(' ='):articles.append([])
            if articles:articles[-1].append(line)
        ids=[self.encode('\n'.join(a)+'\n') for a in articles]
        self.articles[split]=(torch.tensor([i for v in ids for i in v],dtype=torch.long),np.cumsum(list(map(len,ids))))
        return self.articles[split]
    def __call__(self,x):
        if self.name=='tiny':return self.m(input_ids=x).logits
        return self.m.head(self.m(x,n_loops=32)['hidden'])
def generate(net,x,labels=None):
    outputs=[];logs=[]
    for j in range(32):
        logits=net(x)[:,-1]
        z=logits.argmax(-1,keepdim=True)
        outputs.append(z);logs.append(logits.clone())
        if j==0:pref.record()
        if j!=31:x=torch.cat([x,z if labels is None else labels[:,j:j+1]],1)
    return torch.cat(outputs,1).cpu(),None,torch.stack(logs,1)
def qmetrics(y,z,t):
    logits=y[0].float()
    return dict(correct=int((logits.argmax(-1)==t[0]).sum()),nll=F.cross_entropy(logits,t[0],reduction='none').tolist(),
                agree=int((logits.argmax(-1)==z[0].argmax(-1)).sum()),logit_bad=int((y.view(torch.int32)!=z.view(torch.int32)).sum()),maxerr=float((y-z).abs().max()))
def traces(net,x,linear=False):
    att=[];mm=[]
    fn=F.scaled_dot_product_attention
    def capture(q,k,v,*args,**kw):
        y=fn(q,k,v,*args,**kw)
        att.append([u.clone() for u in (q,k,v,y)])
        return y
    def operands(mod,args,o):
        if args[0].ndim==3:mm.append((mod,args[0].clone(),o.clone()))
    hooks=[l.register_forward_hook(operands) for l in net.m.modules() if isinstance(l,torch.nn.Linear)] if linear else []
    F.scaled_dot_product_attention=capture
    try:y=net(x)
    finally:
        F.scaled_dot_product_attention=fn
        for h in hooks:h.remove()
    assert len(att)==net.stages*net.depth
    return y,att,mm
def inspect(net,x,y,greedy,key):
    n=net.n;p=net.stages;L=net.depth
    whole=torch.cat([x,greedy[:,:31].cuda()],1)
    full,t,mm=traces(net,whole,True)
    last=full[:, -2].clone()
    last.scatter_(1,whole[:,-1:],-torch.inf)
    other=whole.clone();other[:,-1]=last.argmax(-1)
    alt,tt,_=traces(net,other)
    assert (whole[:,-1]!=other[:,-1]).all()
    def eq(a,b):return int((a.view(torch.int32)!=b.view(torch.int32)).sum())
    kv_bad=sum(eq(a[:,:,:-1],b[:,:,:-1]) for a0,b0 in zip(t,tt) for a,b in zip(a0[1:3],b0[1:3]))
    check=0;total=0
    for q,k,v,o in t:
        ref=F.scaled_dot_product_attention(q[:,:,-1:],k,v)
        check+=eq(ref,o[:,:,-1:]);total+=ref.numel()
    weights={}
    for mod,u,v in mm:
        if u.size(1)<256:continue
        k=(u.size(-1),v.size(-1))
        if k not in weights:weights[k]=[]
        weights[k].append((mod,u[0],v[0]))
    for k,ops in weights.items():
        sampled=ops[::max(1,len(ops)//8)][:8]
        for r in [1,2,4,8,16,32,64,128,256]:
            changes=sum(eq(op(u[-r:].contiguous()),v[-r:]) for op,u,v in sampled)
            record('grouping',**key,inputs=k[0],outputs=k[1],rows=r,observations=len(sampled),changed=changes,total=r*k[1]*len(sampled))
    for axis,kind in [(1,'k'),(2,'v')]:
        u=torch.stack([r[axis] for r in t]).view(p,L,-1,n+31,64)
        u=u-u.mean(-2,keepdim=True)
        sim=lambda v:float(F.cosine_similarity(u[:-1],v,dim=-1).mean())
        align=sim(u[1:]);neg=sim(u[1:].roll(29,-2))
        G=u.flatten(1)@u.flatten(1).T
        ev=torch.linalg.eigvalsh(G.double()).clamp_min(0).flip(0)
        record('alignment',**key,axis=kind,adjacent=align,shifted=neg,spectrum=(ev/ev.sum()).tolist())
    stats=dict(**key,common_words=sum(v[:,:,:-1].numel() for row in t for v in row[1:3]),common_kv_mismatch=kv_bad,single_query_mismatch=check,attn_words=total,
             first_logits=eq(full[:,n-1],y[:,0]),extended_bad=eq(full[:,n-1:],y),extended_ids=int((full[:,n-1:].argmax(-1)!=greedy.cuda()).sum()))
    print('prefix',stats);record('diagnostic',**stats)

    # Retain exact queries and single copies of the GQA heads for reproduction.
    scale=t[0][1].shape[1]//2
    torch.save(dict(prompt=x.cpu(),ids=greedy,alternate=other[:,-1].cpu(),logits=y.cpu(),q=torch.stack([r[0][:,:,-32:] for r in t]).cpu(),
                    k=torch.stack([r[1][:,::scale] for r in t]).cpu(),v=torch.stack([r[2][:,::scale] for r in t]).cpu(),attention=torch.stack([r[3][:,:,-32:] for r in t]).cpu()),out/(net.name+'-source.pt'))
def peer_native(net,x):
    seq=[]
    for i in range(32):
        z=net(x)[:,-1].argmax(-1,keepdim=True);seq.append(z)
        if i==0:pref.record()
        if i!=31:x=torch.cat([x,z],1)
    return torch.cat(seq,1).cpu(),None,None
