"""Measure full causal generation with paired prompts, balanced orders and all setup itemized."""
import torch, random, gc, math, time, subprocess, statistics as stats
import numpy as np
from ledger import read, write, OLD, DIR
from fast_ouro import decode, Decoder, forward
from evidence import streams,boot
from sparse import Projected
from fresh import select

def now():
    torch.cuda.synchronize()
    return time.perf_counter()*1000

def interval(values,seed=217):
    sample=np.array(values,dtype=float)
    dist=np.random.default_rng(seed).choice(sample,(20000,len(sample)))
    return [float(np.median(sample)),*np.quantile(np.median(dist,axis=1),[.025,.975]).tolist()]

def panel(tok,cfg):
    if 'source_run' in cfg:
        return read(DIR/'jobs'/cfg['source_run']/'panel.json')
    if 'partition' in cfg:return select(tok,cfg['partition'])
    return read(OLD/'prompts.json')['validation'][:32]

def prompt(rows,tok,start,b,c,n,teacher=False):
    items=[]
    for j in range(b):
        idx=(start+j)%len(rows)
        if teacher:
            tail=rows[idx]['ids'][:129+n]
            assert len(tail)==129+n
            need=c-128
        else:
            tail=[]; need=c+1
        seq=[]
        # When teacher forcing, history comes only from other articles.
        for z in range(len(rows)-int(teacher)):
            if len(seq)>=need:break
            row=rows[(idx+z+int(teacher))%len(rows)]
            seq.extend(row['ids']);seq.append(tok.eos_token_id)
        assert len(seq)>=need,(len(seq),need)
        items.append(seq[:need]+tail)
    return torch.tensor(items,device='cuda')

def timed(m,ids,n,mode,pools):
    b=ids.size(0);c=ids.size(1)-1
    torch.cuda.reset_peak_memory_stats()
    split=[];fallback=0
    start=now()
    if mode=='native':
        cache=forward(m,ids[:,:c]).past_key_values
        split.append(now()-start)
        x=ids[:,c:]
        tokens=[]
        for _ in range(n):
            x=forward(m,x,cache).logits.argmax(-1)
            tokens.append(x)
        gen=torch.cat(tokens,1).tolist()
    else:
        if mode not in pools:
            pools[mode]=Decoder(m,b,c+n) if mode=='reusable' else Projected(m,b,c+n,mode)
        pool=pools[mode];before=pool.fallbacks
        pre=decode.write_prefix
        def monitor(*args):
            t=now()
            cache=pre(*args)
            split.append(now()-t)
            return cache
        decode.write_prefix=monitor
        try:
            y,cache=pool.request(ids,n)
            gen=y.tolist()
        finally:
            decode.write_prefix=pre
        fallback=pool.fallbacks-before
    end=now()
    assert len(split)==1
    assert len(cache.key_cache)==96 and all(z.size(2)==c+n for z in cache.key_cache+cache.value_cache)
    return dict(ids=gen,ms=(end-start-split[0])/n,prefill_ms=split[0],request_ms=end-start,
                fallbacks=fallback,raw_peak_mib=torch.cuda.max_memory_allocated()/2**20)

def summarize(case,mode):
    by={(r['repeat'],r['mode']):r for r in case}
    rows=[r for r in case if r['repeat']>=0 and r['mode']==mode]
    def deltas(name,field):
        return interval([100*(1-r[field]/by[r['repeat'],name][field]) for r in rows])
    def differences(r):
        return int(np.sum(np.array(r['ids'])!=np.array(by[r['repeat'],'native']['ids'])))
    cold=by[-1,mode]
    return dict(ms=interval([r['ms'] for r in rows]),request_ms=interval([r['request_ms'] for r in rows]),
                tokens_s=rows[0]['batch']*1000/stats.median(r['ms'] for r in rows),
                prefill_ms=interval([r['prefill_ms'] for r in rows]),cold_request_ms=cold['request_ms'],
                cold_peak_mib=cold['peak_mib'],peak_mib=max(r['peak_mib'] for r in rows),
                mismatch=sum(differences(r) for r in rows),cold_mismatch=differences(cold),
                fallbacks=sum(r['fallbacks'] for r in rows)+cold['fallbacks'],
                ids=sum(len(r['ids'])*len(r['ids'][0]) for r in rows),
                saving={k:deltas(k,'ms') for k in ('reusable','native')},
                total_saving={k:deltas(k,'request_ms') for k in ('reusable','native')})

def occupancy(isolate):
    import os
    pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    entries=[tuple(map(str.strip,row.split(','))) for row in pids.splitlines() if row.strip()]
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    assert [r for r in entries if isolate or r[0]==uuid]==[(uuid,os.environ['OUR_NVML_PID'])],entries
    return pids.splitlines()

def run_generation(m,tok,job,out,run,rows):
    cfg=job['config']; n=cfg['steps'];reps=cfg['repeats']
    modes=['native','reusable',cfg['mode']]
    rng=random.Random(cfg['seed'])
    records=[];cases=[]
    start=now();decode.pack(m);pack=now()-start
    print('one-time packing ms',pack)
    for case_num,(b,c) in enumerate(cfg['workloads']):
        pools={};footprint={};case=[]
        gc.collect();torch.cuda.empty_cache()
        prime=prompt(rows,tok,0,b,c,n)
        timed(m,prime,2,'native',pools)
        del prime
        order=[rng.sample(modes,len(modes))]
        assert reps%2==0
        for _ in range(reps//2):
            r=rng.sample(modes,len(modes));order.extend([r,r[::-1]])
        for i,group in enumerate(order,-1):
            pids=occupancy(job['isolate'])
            ids=prompt(rows,tok,3*(i+1),b,c,n)
            for pos,mode in enumerate(group):
                alloc=torch.cuda.memory_allocated()/2**20
                rec=timed(m,ids,n,mode,pools)
                if i==-1:footprint[mode]=torch.cuda.memory_allocated()/2**20-alloc
                peak=rec['raw_peak_mib']-sum(v for k,v in footprint.items() if k!=mode)
                rec.update(mode=mode,batch=b,context=c,order=pos,repeat=i,peak_mib=peak,pids=pids)
                case.append(rec);records.append(rec)
            del ids
            write(out/'samples.json',records)
            print('PAIR',b,c,i,[(r['mode'],round(r['ms'],4)) for r in case[-len(modes):]])
        ss={mode:summarize(case,mode) for mode in modes}
        print('CASE',b,c,ss[cfg['mode']])
        cases.append(dict(batch=b,context=c,methods=ss,resident_extra_mib=footprint))
        write(out/'cases.json',cases)
        del pools
        run.step(case_num+1,saving=ss[cfg['mode']]['saving']['reusable'][0])
    cand=[case['methods'][cfg['mode']] for case in cases]
    return dict(cases=cases,packing_ms=pack,mode=cfg['mode'],metrics=dict(saving=stats.median(x['saving']['reusable'][0] for x in cand),
          agreement=1-sum(x['mismatch'] for x in cand)/sum(x['ids'] for x in cand)),
          timing='Synchronized wall milliseconds per batched autoregressive step excluding only measured prefix construction. Request includes prefill, token transfer, maintenance and any fallback. Cold first request excludes packing, weights and priming of native operators. Peak allocated adjusts for other engines sharing this process.')

def evaluate(m,tok,job,out,run):
    cfg=job['config']
    rows=panel(tok,cfg)
    if 'source_run' not in cfg and 'partition' not in cfg:
        # Use full validation streams long enough for context 8192.
        from data import articles
        from ledger import DATA
        import hashlib
        lengthened={hashlib.sha256(text.encode()).hexdigest():text for text in articles(DATA,'validation')}
        rows=[dict(article_sha256=p['article_sha256'],ids=tok.encode(lengthened[p['article_sha256']],add_special_tokens=False,verbose=False)) for p in rows]
    write(out/'panel.json',rows)
    if cfg.get('teacher'):
        from quality import score
        return score(m,tok,job,out,run,rows)
    return run_generation(m,tok,job,out,run,rows)
