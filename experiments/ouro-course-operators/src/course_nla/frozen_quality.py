"""Audit the precommitted set against unaltered four-pass Ouro at every position."""
import math,torch,gc
from pathlib import Path
import frozen
from original import trace_original,create,check_original,pilot_model
from fast_ouro import decode
from panels import sha,select,kv_stats
from tracebank import ROOT,now
from ledger import read,write,digest

def test_panel(job,tok):
    frozen.validate_spec(job)
    inputs,manifest=select(tok,'test',job['sizes'],job['final_seed'])
    test_docs={a[0] for a in manifest['articles']}
    history=[(job['source'],'train'),(job['source'],'validation'),(job['other_valid'],'validation'),
             (job['map_source'],'calibration')]
    for sid,name in history:
        previous=read(ROOT/sid/(name+'.json'))
        docs={a[0] for a in previous['articles']}
        assert not (test_docs & docs),(name,'overlap')
    return inputs,manifest

def digest_scores(z):
    return sha(z.float().cpu().contiguous().numpy().tobytes())

def stats(scores,labels):
    logits=scores.double()
    assert logits.isfinite().all() and scores.shape[-1]==49152
    pred=logits.argmax(-1)
    result=dict(ids=pred.tolist())
    if labels is not None:
        loss=torch.logsumexp(logits,2)-logits.gather(2,labels[:,:,None]).squeeze(2)
        result.update(loss=loss.tolist(),correct=int((pred==labels).sum()),nll_sum=float(loss.sum()))
    return result

def aggregates(runs,arms):
    ans={}
    for k in arms:
        def rows(mode):return [z[mode]['methods'][k] for z in runs]
        ts=rows('teacher')
        gs=rows('greedy')
        n=sum(sum(len(x) for x in r['ids']) for r in ts)
        correct=sum(r['correct'] for r in ts)
        nll=sum(r['nll_sum'] for r in ts)/n
        record=dict(n=n,correct=correct,accuracy=correct/n,nll=nll,perplexity=math.exp(nll))
        for mode,group in [('teacher',ts),('greedy',gs)]:
            if k=='native':continue
            bad=sum(r['id_diff'] for r in group)
            record[mode]=dict(disagree=bad,agreement=1-bad/n,
                logit_words=sum(r['logit_diff'] for r in group),max_logit=max(r['max_logit'] for r in group),
                kv_diff=sum(r['kv']['words'] for r in group),max_kv=max(r['kv']['max_abs'] for r in group),
                kv_words=sum(r['kv']['total'] for r in group),
                fallbacks=sum(r['fallbacks'] for r in group),guard_min=min(r['gap'] for r in group))
        ans[k]=record
    return ans

def evaluate(m,tok,job,out,step):
    data,manifest=test_panel(job,tok)
    write(out/'test.json',manifest)
    b,c=job['workload']
    panels=data[b,c].cuda()
    original,_=pilot_model(Path('/tmp/Ouro-1.4B'),'cuda',torch.bfloat16)
    check_original(m,original)
    decode.pack(m);m.gate_table=decode.make()
    step()
    runs=[dict(group=i,prompt_sha=sha(x.numpy().tobytes()),labels=x[:,c+1:c+33].tolist()) for i,x in enumerate(data[b,c])]
    # Avoid co-resident 8k banks on a single H100. Repeat the original
    # teacher and greedy references in wave two, with bit-identical checks.
    allarms=job['names']
    chunks=[allarms[1:]] if c==512 else [job['cohorts']['A'][1:],job['cohorts']['B'][2:]]
    bad=0
    for ix,names in enumerate(chunks):
        engines={}
        for name in names:
            engines[name],_=create(m,b,c,32,job,name,frozen)
            engines[name].warm(c,32)
            step()
        print('AUDIT-POOL',b,c,ix,names)
        for i,ids in enumerate(panels):
            for teacher,mode in [(True,'teacher'),(False,'greedy')]:
                ref,known=trace_original(original,ids,c,teacher=teacher)
                labels=ids[:,c+1:c+33] if teacher else None
                original_rec=stats(ref,labels)
                h=digest_scores(ref)
                group=runs[i].setdefault(mode,dict(original_sha=h,methods={'native':original_rec}))
                assert group['original_sha']==h and group['methods']['native']==original_rec
                for k,engine in engines.items():
                    before=engine.fallbacks
                    scores,kv,gap=engine.execute(ids if teacher else ids[:,:c+1],c,32,teacher=teacher,trace=True)
                    obs=stats(scores,labels)
                    obs.update(gap=gap,fallbacks=engine.fallbacks-before,
                        id_diff=int((scores.argmax(-1)!=ref.argmax(-1)).sum()),
                        logit_diff=int((scores.float().view(torch.int32)!=ref.float().view(torch.int32)).sum()),
                        max_logit=float((scores.float()-ref.float()).abs().max()),kv=kv_stats(known,kv))
                    bad+=obs['id_diff']+obs['logit_diff']+obs['kv']['words']
                    group['methods'][k]=obs
                    del scores,kv
                del ref,known
                step(disagreements=bad)
            if i%5==4:print('SCORED',b,c,ix,i+1,'different',bad)
        del engines,engine
        gc.collect();torch.cuda.empty_cache()
    summary=aggregates(runs,allarms)
    assert len(summary)==12
    a=summary['native']
    write(out/'trajectories.json',runs)
    selected=[s for k,s in summary.items() if k!='native']
    metrics=dict(positions=a['n'],disagreements=bad,perplexity=a['perplexity'],accuracy=a['accuracy'],
              max_delta=max(abs(x['nll']-a['nll']) for x in selected),
              fallbacks=sum(x[mode]['fallbacks'] for mode in ('teacher','greedy') for x in selected))
    print('QUALITY',b,c,metrics)
    return dict(b=b,c=c,summary=summary,metrics=metrics,manifest_digest=digest(manifest),
        generated=[x['greedy']['methods']['native']['ids'] for x in runs],
        trajectories_sha=sha((out/'trajectories.json').read_bytes()),
        scope='Perplexity and next-token accuracy use 32 nonoverlapping shifted targets per row. Greedy continuations always advance on their own tokens. Teacher and greedy tracks compare every logit after exact promotion to FP32 and every live BF16 cache word. Both A and B recompute the native long reference, counted once.')
