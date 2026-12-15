"""Original four-pass greedy trajectories. No test split is accessible in this screen."""
import gc,time,hashlib
from collections import defaultdict
import torch
from fast_ouro import decode,forward
from ledger import write,read
from tracebank import ROOT
from front_feedback import FusedHybrid
from panels import sha,select,kv_stats

LAYERS=(0,11,23)
HEADS=(0,5,10,15)
def trajectory(m,ids,c,deep):
    b=len(ids)
    cache=forward(m,ids[:,:c]).past_key_values
    x=ids[:,c:c+1]
    src=defaultdict(list)
    handles=[]
    def record(name,module,pre=False):
        if pre:
            def hook(mod,args):
                src[name].append(args[0].detach())
            handles.append(module.register_forward_pre_hook(hook))
        else:
            def hook(mod,args,out):
                src[name].append(out)
            handles.append(module.register_forward_hook(hook))
    record('hidden',m.model.norm)
    if deep:
        record('rope',m.model.rotary_emb)
        for i in LAYERS:
            layer=m.model.layers[i]
            record('ff'+str(i),layer.mlp.gate_proj,True)
            record('x'+str(i),layer.self_attn.q_proj,True)
            record('q'+str(i),layer.self_attn.q_proj)
    logits=[]; embedding=[]
    try:
        for t in range(32):
            embedding.append(m.model.embed_tokens(x))
            z=forward(m,x,cache).logits
            logits.append(z)
            x=z.argmax(-1)
    finally:
        for h in handles:h.remove()
    def cube(k):
        assert len(src[k])==4*32
        return torch.cat(src[k],1).view(b,32,4,-1)
    h=cube('hidden')
    scores=torch.cat(logits,1)
    # Match the one-step shapes for the draft references. Do not silently use
    # a tall GEMM that can select a different BF16 winner on a near-tie.
    s=torch.stack([torch.cat([m.lm_head(src['hidden'][t*4+d]) for t in range(32)],1) for d in range(4)],2)
    assert torch.equal(s[:,:,3],scores) and torch.isfinite(s).all()
    res=dict(hidden=h,embedding=torch.cat(embedding,1),arg=s.argmax(-1),top=s.topk(2).values)
    bank={}
    if deep:
        cos,sin=(torch.cat(v,1).view(-1,32,1,1,128) for v in zip(*src['rope']))
        for i in LAYERS:
            q=cube('q'+str(i)).view(b,32,4,16,128)[:,:,:,HEADS]
            a,z=q.chunk(2,-1)
            rot=q*cos+torch.cat((-z,a),-1)*sin
            def stack(t):
                return torch.stack([t[24*d+i][:,HEADS] for d in range(4)],1)
            bank[i]=dict(q=rot,k=stack(cache.key_cache),v=stack(cache.value_cache),
                         x=cube('x'+str(i)),ff=cube('ff'+str(i)))
    return res,scores,cache,bank

def save(path,data):
    torch.save(data,path)
    return dict(file=path.name,bytes=path.stat().st_size,sha256=sha(path.read_bytes()))

def evaluate(m,tok,job,out,step):
    decode.pack(m)
    files=[];cases=[];sources=set();groups=0;rows=0;positions=0
    for original in ('train','validation'):
        sources.update(a[0] for a in read(ROOT/job['source']/(original+'.json'))['articles'])
    splits=job['sizes']
    for split,sizes in splits.items():
        assert split in ('train','validation')
        panels,manifest=select(tok,split,sizes,job['seed'],sources)
        src={x[0] for x in manifest['articles']}
        assert not src & sources
        sources.update(src)
        write(out/(split+'.json'),manifest)
        for b,c,g in sizes:
            engine=FusedHybrid(m,b,c+32) if split=='validation' else None
            if engine:
                tick=time.perf_counter()
                engine.warm(c,32)
                torch.cuda.synchronize()
                print('CAPTURED',b,c,'warm s',time.perf_counter()-tick)
            values=[];checks=[]
            for j,part in enumerate(panels[b,c]):
                ids=part.cuda()
                deep=(j<job['deep_groups'] and b==1)
                res,z,kv,bank=trajectory(m,ids,c,deep)
                if deep:
                    bank={i:{key:t.contiguous().cpu() for key,t in obj.items()} for i,obj in bank.items()}
                    files.append(save(out/f'kv_{split}_{b}_{c}_{j}.pt',bank))
                if engine:
                    z2,kv2,gap=engine.execute(ids[:,:c+1],c,32,trace=True)
                    assert z2.shape==z.shape
                    ck=dict(index=j,gap=gap,logits=(z2.float()!=z.float()).sum().item(),
                            ids=(z2.argmax(-1)!=res['arg'][:,:,3]).sum().item(),
                            kv=kv_stats(kv,kv2),fallback=engine.fallbacks,
                            waves=getattr(engine,'last_waves',None),revised=engine.last_revision)
                    checks.append(ck)
                    del kv2,z2
                del kv,z,bank
                values.append({k:v.cpu() for k,v in res.items()})
                groups+=1;rows+=b;positions+=b*32
                step(positions=positions)
            data={k:torch.cat([a[k] for a in values]) for k in values[0]}
            data['input']=panels[b,c].flatten(0,1).clone()
            files.append(save(out/f'h_{split}_{b}_{c}.pt',data))
            case=dict(split=split,b=b,c=c,groups=g,reference=checks,
                      matches=(data['arg'][:,:,:3]==data['arg'][:,:,3:]).double().mean((0,1)).tolist())
            cases.append(case)
            print('CASE',split,b,c,case['matches'],len(checks),'audited')
            write(out/'index.json',dict(files=files,cases=cases))
            del engine
            gc.collect();torch.cuda.empty_cache()
    q=[a for r in cases for a in r['reference']]
    metrics=dict(positions=positions,groups=groups,audited=len(q),mismatch=sum(a['ids'] for a in q),
                 logit_changes=sum(a['logits'] for a in q),kv_changes=sum(a['kv']['words'] for a in q),
                 fallbacks=max(a['fallback'] for a in q),min_gap=min(a['gap'] for a in q))
    return dict(files=files,cases=cases,layers=LAYERS,heads=HEADS,metrics=metrics)
