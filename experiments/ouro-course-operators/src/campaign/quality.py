"""Teacher-forced replay through exactly the graphs used for generation."""
import gc,math,numpy as np,torch
from fast_ouro import decode,forward,Decoder
from sparse import Projected
from trial import prompt,occupancy
from ledger import write
from evidence import boot

def collect(m,pool,ids,c,n):
    if pool is None:
        cache=forward(m,ids[:,:c]).past_key_values
        logits=[forward(m,ids[:,c+i:c+i+1],cache).logits.clone() for i in range(n)]
        return torch.cat(logits,1),cache,None
    pool.warm(c,n)
    if hasattr(pool,'clear_keys'):pool.clear_keys(c,n)
    end=(c+n+pool.tile-1)//pool.tile*pool.tile
    pool.slab[1,:,:,:,c:end].zero_()
    cache=decode.write_prefix(m,ids[:,:c],pool.slab)
    logits=[];gaps=[]
    for i in range(n):
        pos=c+i
        g=pool.graphs[pos//pool.tile*pool.tile]
        if i==0 or pos%pool.tile==0:
            g.slot.fill_(pos)
            g.reject.zero_()
        g.tokens.copy_(ids[:,pos:pos+1])
        g.graph.replay()
        logits.append(g.logits.clone())
        gaps.append(g.gap.clone())
    gap=torch.stack(gaps).amin().item()
    assert math.isfinite(gap) and gap>256,('teacher safety rejection',gap)
    for bank,dst in zip((cache.key_cache,cache.value_cache),pool.slab):
        bank[:]=list(dst[:,:,:,:c+n].unbind(0))
    return torch.cat(logits,1),cache,gap

def score(m,tok,job,out,run,rows):
    cfg=job['config'];decode.pack(m)
    modes=['native','reusable']+cfg.get('arms',[cfg['mode']])
    cases=[]
    for idx,(b,c) in enumerate(cfg['workloads']):
        n=cfg['steps'];count=cfg['articles']
        assert count%b==0 and count<=len(rows)
        gc.collect();torch.cuda.empty_cache()
        pools={k:(None if k=='native' else Decoder(m,b,c+n) if k=='reusable' else Projected(m,b,c+n,k)) for k in modes}
        mx={k:dict(logit=0.,kv=0.,gap=None) for k in modes}
        evidence={k:[] for k in modes}
        for st in range(0,count,b):
            occupancy(job['isolate'])
            ids=prompt(rows,tok,st,b,c,n,True)
            target=ids[:,c+1:c+n+1].reshape(-1)
            for k,pool in pools.items():
                logits,cache,gap=collect(m,pool,ids,c,n)
                z=logits.float().reshape(-1,logits.size(-1))
                if k=='native':
                    ref=z;original=cache
                else:
                    mx[k]['logit']=max(mx[k]['logit'],(z-ref).abs().max().item())
                    mx[k]['gap']=min(mx[k]['gap'] or math.inf,gap)
                    error=[(a-bb).abs().max() for a,bb in zip(cache.key_cache+cache.value_cache,original.key_cache+original.value_cache)]
                    mx[k]['kv']=max(mx[k]['kv'],torch.stack(error).max().item())
                tokens=z.argmax(1)
                detail=torch.stack((-z.log_softmax(1).gather(1,target[:,None]).flatten(),tokens==target,tokens==ref.argmax(1)),1)
                evidence[k].extend(detail.reshape(b,n,3).double().mean(1).cpu().tolist())
                del logits,z,cache
            del original,ref,ids
            print('QA',b,c,st+b,mx)
        summary={}
        for name,obs in evidence.items():
            a=np.asarray(obs);gap=a-np.asarray(evidence['native'])
            summary[name]=dict(ppl=math.exp(a[:,0].mean()),accuracy=a[:,1].mean(),agreement=a[:,2].mean(),
                 max_logit=mx[name]['logit'],max_kv=mx[name]['kv'],min_guard=mx[name]['gap'],
                 nll_gap=gap[:,0].mean(),nll_ci=boot(gap[:,0]),acc_ci=boot(gap[:,1]))
        cases.append(dict(batch=b,context=c,scores=summary,articles=count,steps=n))
        write(out/f'articles_{b}_{c}.json',dict(sha=[r['article_sha256'] for r in rows[:count]],columns=['mean_nll','accuracy','agreement'],scores=evidence))
        write(out/'quality.json',cases)
        print('SCORES',summary)
        run.step(idx+1,ppl=summary[cfg['mode']]['ppl'],agreement=summary[cfg['mode']]['agreement'])
        del pools,pool
    chosen=cases[-1]['scores'][cfg['mode']]
    return dict(cases=cases,metrics=dict(ppl=chosen['ppl'],agreement=chosen['agreement']))
