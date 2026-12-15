"""Interleaved request and separately synchronized decode timing.
No inference-time trace inputs. Individual IDs and timings retained for every call.
"""
import gc, random, math, time, itertools, importlib, hashlib
import numpy as np
import torch
from duel import now, occupancy, timed, uninterrupted
from ledger import read,write
from tracebank import ROOT,load,SHAPES
from panels import kv_stats,sha
from front_feedback import FusedHybrid
from fast_ouro import decode
from draft_front import EarlyFront
from draft_pair import EarlyPair

def paired_schedule(names,g,repeats,seed):
    # Repeat each exact prompt in reverse order. Cycle through slots within
    # every block of n prompt groups and randomize which arm starts it.
    rng=random.Random(seed)
    n=len(names)
    assert repeats%2==0 and (g%n==0 or (n%2==0 and g%n==n//2))
    res=[]
    for rep in range(0,repeats,2):
        groups=list(range(g));rng.shuffle(groups)
        current=[]
        for i,k in enumerate(groups):
            if i%n==0:
                a=list(names);rng.shuffle(a)
                idx=list(range(0,n,2))+list(range(1,n,2))
            j=idx[i%n]
            order=a[j:]+a[:j]
            current.append((k,rep,order))
        res.extend(current)
        rng.shuffle(current)
        res.extend((k,rep+1,a[::-1]) for k,_,a in current)
    return res

def summarize(records,names,seed):
    rng=np.random.default_rng(seed)
    def interval(x,draw):
        v=np.asarray(x,float)
        return [float(np.median(v)),*np.quantile(np.median(v[draw].reshape(len(draw),-1),axis=1),[.025,.975]).tolist()]
    def stat(endpoint):
        a=[x for x in records if x['endpoint']==endpoint]
        a.sort(key=lambda t:(t['group'],t['repeat']))
        g=len({x['group'] for x in a})
        draw=rng.integers(g,size=(20000,g))
        y={k:np.asarray([x['timings'][k][endpoint] for x in a]).reshape(g,-1) for k in names}
        v={k:dict(ms=interval(y[k],draw),p95=float(np.percentile(y[k],95)),
                  fallback=sum(x['timings'][k]['fallbacks'] for x in a)) for k in names}
        for k in names:
            v[k]['vs']={}
            for ref in names:
                if ref==k:continue
                pct=100*(1-y[k]/y[ref])
                before=np.array([x['order'].index(k)<x['order'].index(ref) for x in a])
                def med(m):
                    return float(np.median(pct.ravel()[m])) if m.any() else None
                v[k]['vs'][ref]=dict(pct=interval(pct,draw),diff_ms=interval(y[ref]-y[k],draw),
                                     wins=int((y[k]<y[ref]).sum()),first=med(before),second=med(~before))
        return dict(groups=g,blocks=len(a),methods=v)
    return {e:stat(e) for e in ('request_ms','ms')}

def create(m,b,c,n,job,k,builder):
    if k=='incumbent':return FusedHybrid(m,b,c+n),{}
    draft,info=builder.build(m,b,c,k,job)
    engine=(EarlyFront if b==1 else EarlyPair)(m,b,c+n)
    engine.draft=draft
    return engine,info

def audit(m,b,c,ids,pools,refids):
    output={}
    for k,obj in pools.items():
        scores,kv,gap=obj.execute(ids,c,32,trace=True)
        if k=='incumbent':
            ref=scores.clone()
            original=kv
        output[k]=dict(gap=gap,greedy_mismatch=int((scores.argmax(-1)!=refids).sum()),
                       logit_diff=int((scores!=ref).sum()),max_logit=float((scores-ref).abs().max()),
                       kv=kv_stats(kv,original) if k!='incumbent' else None)
    return output

def evaluate(m,tok,job,out,step):
    names=job['names']; assert names[0]=='incumbent'
    builder=importlib.import_module(job['builder'])
    common=torch.cuda.memory_allocated()/2**20
    t=now();decode.pack(m);m.gate_table=decode.make();shared=now()-t
    setup=dict(model_mib=common,pack_and_lut_ms=shared,packed_mib=torch.cuda.memory_allocated()/2**20)
    step()
    if hasattr(builder,'prepare'):
        setup['validation_prep']=builder.prepare(m,tok,job,out,step)
    cases=[];metrics={};blocks=0;bad=0;fallback=0
    for ci,(b,c) in enumerate(job['shapes']):
        n=32
        gc.collect();torch.cuda.empty_cache()
        key=f'b{b}c{c}'
        source=load(job.get('evaluation_source',job),f'h_validation_{b}_{c}.pt')
        prompts=source['input'][:,:c+1].reshape(-1,b,c+1).contiguous()
        reference=source['arg'][:,:,3].reshape(-1,b,n)
        g=len(prompts)
        pools={};memory={}
        for k in names:
            occupancy(job['isolate'])
            before=torch.cuda.memory_allocated()/2**20
            torch.cuda.reset_peak_memory_stats()
            start=now()
            pools[k],info=create(m,b,c,n,job,k,builder)
            prep=now()-start
            start=now();pools[k].warm(c,n);build=now()-start
            memory[k]=dict(construction_ms=prep,capture_ms=build,
                           resident_mib=torch.cuda.memory_allocated()/2**20-before,
                           build_peak_mib=torch.cuda.max_memory_allocated()/2**20-before,details=info)
            first=uninterrupted(m,prompts[0],n,k,pools)
            memory[k].update(first_ms=first['request_ms'],first_correct=first['ids']==reference[0].tolist())
            if hasattr(getattr(pools[k],'draft',None),'diagnostic'):
                memory[k]['numerical_check']=pools[k].draft.diagnostic()
            assert memory[k]['first_correct'],(k,'warmup IDs')
            print('BUILD',key,k,round(prep,3),round(build,3),round(memory[k]['resident_mib'],1))
            step()
        background=torch.cuda.memory_allocated()/2**20
        audit_rows=[]
        for i in range(job['audit_groups']):
            check=audit(m,b,c,prompts[i],pools,reference[i])
            audit_rows.append(check)
            for k,row in check.items():
                bad+=row['greedy_mismatch']+row['logit_diff']+(row['kv'] or {}).get('words',0)
            step()
        print('AUDIT',key,'cumulative mismatches',bad)
        # Equal warm-up before the randomized paired comparison.
        for k in names[::-1]:
            row=uninterrupted(m,prompts[-1],n,k,pools)
            assert row['ids']==reference[-1].tolist()
        pairs=[]
        for pi,endpoint in enumerate(('request_ms','ms')):
            sched=paired_schedule(names,g,job['repeats'][pi],job['seed']+100*ci+pi)
            for ix,(i,rep,order) in enumerate(sched):
                occupancy(job['isolate'])
                ids=prompts[i]
                expect=reference[i].tolist()
                entry=dict(group=i,repeat=rep,endpoint=endpoint,order=order,timings={})
                for k in order:
                    row=(uninterrupted if endpoint=='request_ms' else timed)(m,ids,n,k,pools)
                    row['mismatch']=sum(int(x!=y) for aa,bb in zip(row['ids'],expect) for x,y in zip(aa,bb))
                    row['waves']=getattr(pools[k],'last_waves',None)
                    row['revisions']=pools[k].last_revision
                    row['adjusted_peak_mib']=row['raw_peak_mib']-sum(memory[q]['resident_mib'] for q in names if q!=k)
                    bad+=row['mismatch'];fallback+=row['fallbacks']
                    entry['timings'][k]=row
                pairs.append(entry)
                blocks+=1
                if ix%4==3 or ix+1==len(sched):step(pairs=blocks,mismatch=bad)
        occupancy(job['isolate'])
        write(out/(key+'.json'),pairs)
        summary=summarize(pairs,names,job['seed']+ci)
        for k in names[1:]:
            gain=[summary[e]['methods'][k]['vs']['incumbent']['pct'] for e in ('ms','request_ms')]
            print('PAIRED',key,k,'split,request',gain)
            metrics[key+'_'+k]=gain[1][0]
        cases.append(dict(b=b,c=c,setup=memory,background_mib=background,audits=audit_rows,summary=summary))
        write(out/'partial.json',cases)
        del pools,prompts,reference,source
    metrics.update(mismatch=bad,fallbacks=fallback,pairs=blocks)
    return dict(cases=cases,metrics=metrics,setup=setup,
                uncertainty='Median over paired relative differences in percent, with 20,000 percentile resamples of intact prompt or batch groups. Units are warm synchronized wall ms. Audit replays and build costs are separate.')
