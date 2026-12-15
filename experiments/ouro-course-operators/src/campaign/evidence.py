"""Fixed article boundaries and shared, causal attention fixtures."""
import fcntl, hashlib, os, math
from collections import Counter
import torch
import numpy as np
from ledger import read, write, DIR, DATA, OLD, HISTORY
from fast_ouro import forward
from data import articles

def traces():
    def boundaries(p):
        z=torch.load(p,map_location='cuda',weights_only=True).reshape(32,64,4,2048)
        return z.flatten(0,1).float()
    old=OLD/'loop-oracle-states'
    extra=HISTORY/'jobs/07adaebb-4b3a-421b-bd49-1dd0fb613487'
    h=torch.cat([boundaries(old/'calibration.pt')]+[boundaries(extra/f'boundary_{i:03}.pt') for i in range(32,256,32)])
    v=boundaries(old/'validation.pt')
    t=torch.tensor([p['ids'][129:193] for p in read(OLD/'prompts.json')['validation'][:32]],device='cuda').flatten()
    assert h.isfinite().all() and v.isfinite().all() and t.numel()==2048
    return h,v,t

def boot(diff):
    draws=np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(1)
    return np.quantile(draws,[.025,.975]).tolist()
def head(m,x):
    # Preserve the pilot batch and GEMV path.
    return torch.stack([m.lm_head(z.contiguous()).float() for z in x.to(torch.bfloat16).reshape(-1,8,64,2048).transpose(1,2).reshape(-1,8,2048)]).view(-1,64,8,49152).transpose(1,2).reshape(-1,49152)
def metrics(l,t,ref):
    a=l.argmax(1)
    return torch.stack((-l.log_softmax(1).gather(1,t[:,None]).flatten(),a==t,a==ref),1).view(-1,64,3).double().mean(1).cpu().numpy()
class Compare:
    def __init__(self,m,v,t,out):
        self.m,self.v,self.t,self.out=m,v,t,out
        self.rows={}
        self.summary={}
        l=head(m,v[:,3])
        self.ref=l.argmax(1)
        self.rows['dense4']=metrics(l,t,self.ref)
        self.rows['dense3']=metrics(head(m,v[:,2]),t,self.ref)
        self.add('dense4',v[:,3])
        self.add('dense3',v[:,2])
    def add(self,name,x):
        pred=x.bfloat16().float()
        if name not in self.rows:self.rows[name]=metrics(head(self.m,pred),self.t,self.ref)
        vals=self.rows[name]
        diff=vals-self.rows['dense4']
        s=dict(ppl=math.exp(vals[:,0].mean()),accuracy=vals[:,1].mean(),agreement=vals[:,2].mean(),
               energy=1-((pred-self.v[:,3]).square().sum()/(self.v[:,2]-self.v[:,3]).square().sum()).item(),
               nll_gap=diff[:,0].mean(),nll_ci=boot(diff[:,0]),acc_gap_ci=boot(diff[:,1]),vs3_nll_ci=boot(vals[:,0]-self.rows['dense3'][:,0]))
        self.summary[name]=s
        write(self.out/'articles.json',{k:r.tolist() for k,r in self.rows.items()})
        print(name,s)
        return s

def streams(tok,split):
    """Keep calibration in the already used 256 articles, and validation disjoint."""
    assert split in ('calibration','validation')
    prompts=read(OLD/'prompts.json')
    cal={p['article_sha256'] for p in prompts['calibration'][:256]}
    source='train' if split=='calibration' else 'validation'
    ids=[]; spans=[]
    for text in articles(DATA,source):
        sha=hashlib.sha256(text.encode()).hexdigest()
        if (sha in cal)!=(source=='train'):continue
        row=tok.encode(text,add_special_tokens=False,verbose=False)+[tok.eos_token_id]
        spans.append([len(ids),len(ids)+len(row),sha])
        ids+=row
        if len(ids)>=4*8224:break
    assert len(ids)>=4*8224
    return ids,spans

def capture(m,tok,split,context):
    from torch.nn import functional as F
    counts=Counter(streams(tok,'calibration')[0][:4*8224])
    ids,spans=streams(tok,split)
    # Pass (zero-based), physical layer and head, fixed before any scoring.
    picks=[(0,0,2),(0,17,11),(1,5,4),(1,22,12),(2,9,8),(2,16,7),(3,2,13),(3,23,1)]
    heads={24*p+l:h for p,l,h in picks}
    raw={x:[] for x in ('q','k','v','target','token_ids','rare')}
    meta=[]
    for i in range(4):
        # The short example is the suffix of the same long context.
        start=i*8224+8192-context
        seq=ids[start:start+context+32]
        x=torch.tensor(seq,device='cuda')[None]
        cache=forward(m,x[:,:context]).past_key_values
        queries={j:[] for j in heads}; targets={j:[] for j in heads}
        original=F.scaled_dot_product_attention
        def observe(query,key,value,*a,**kw):
            nonlocal calls
            j=calls; calls+=1
            y=original(query,key,value,*a,**kw)
            if j in heads:
                assert query.shape==(1,16,1,128) and key.shape[2]==context+step+1
                queries[j].append(query[0,heads[j],0].clone())
                targets[j].append(y[0,heads[j],0].clone())
            return y
        try:
            F.scaled_dot_product_attention=observe
            for step in range(32):
                calls=0
                cache=forward(m,x[:,context+step:context+step+1],cache).past_key_values
                assert calls==96,calls
        finally:
            F.scaled_dot_product_attention=original
        for j,h in heads.items():
            raw['q'].append(torch.stack(queries[j]))
            raw['target'].append(torch.stack(targets[j]))
            raw['k'].append(cache.key_cache[j][0,h].clone())
            raw['v'].append(cache.value_cache[j][0,h].clone())
            raw['token_ids'].append(x[0,context:].clone())
            raw['rare'].append(torch.tensor([counts[z]<=2 for z in seq[context:]],device='cuda'))
            meta.append(dict(stream=i,pass_id=j//24+1,layer=j%24,head=h,offset=start,
                             articles=[z for a,b,z in spans if a<start+context+32 and b>start]))
        del cache
        print('Captured',split,context,i,flush=True)
    pack={k:torch.stack(v).cpu() for k,v in raw.items()}
    pack.update(meta=meta,rare_rule='input count at most 2 in first 32896 calibration tokens',
                source_run=os.environ['ORX_RUN_ID'],split=split,context=context)
    return pack

def attention(m,tok,split,context,out):
    assert context in (512,8192)
    root=DIR/'traces'
    root.mkdir(exist_ok=True)
    p=root/f'post_rope_{split}_{context}.pt'
    with open('/tmp/ouro-advanced-'+p.stem+'.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not p.exists():
            pack=capture(m,tok,split,context)
            tmp=p.with_suffix('.tmp')
            torch.save(pack,tmp);tmp.replace(p)
        else:
            pack=torch.load(p,weights_only=True,map_location='cpu')
        assert pack['split']==split and pack['context']==context
        assert pack['q'].shape==(32,32,128) and pack['k'].shape==(32,context+32,128)
        write(out/(p.stem+'.json'),dict(path=str(p),source_run=pack['source_run'],rare=pack['rare'].sum().item(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return {k:v.cuda() if torch.is_tensor(v) else v for k,v in pack.items()}
