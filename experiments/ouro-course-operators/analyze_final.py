"""Audit exported frozen results offline. Run generate_tables.py first.
Python 3.10+ and NumPy. Uses the JSON evidence and no accelerator.
No timing statistic is compared between unpaired cohorts.
"""
from pathlib import Path
import math, csv, json, hashlib, collections, random
import numpy as np
from generate_tables import HERE, read, write, digest, validate

REG = read(HERE / 'Registry.json')
SPEC = read(HERE / 'Frozen.json')
METHODS = {
    'margin': ('A', 'nearest', 'Margin-weighted LDL rounding'),
    'isotropic': ('A', 'full', 'Rank-128 residual prediction'),
    'rivals': ('A', 'isotropic', 'Two-sided gap projection'),
    'direct': ('B', 'vote', 'Prefix kernel ridge'),
    'leverage': ('B', 'mass', 'Vocabulary leverage')
}
KEY = {'A': 'finala', 'B': 'finalb'}
QKEY = ('qualshort', 'quallong', 'qualbatch')
AB = ((1,512),(1,8192),(4,512))
assert list(map(tuple, SPEC['shapes'])) == list(AB)
N_BOOT = 50000

def path(key):
    return HERE/'evidence'/REG[key]['run']

def canonical(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',',':')).encode()).hexdigest()

def close(x, y):
    assert math.isclose(x, y, rel_tol=2e-12, abs_tol=1e-10), (x,y)

def verify(key):
    state, r = validate(path(key), REG[key])
    j = state['job']
    assert digest(HERE/'Frozen.json') == j['freeze_hash']
    for k in ('seed','final_seed','shapes','sizes','cohorts','rank','ridge','landmarks','scale',
              'map_source','map_hash','packed_source','packed_hash','layout','list_source','list_hash','rows'):
        assert SPEC[k] == j[k], k
    return j, r

def overlap(man):
    """Keep whole prompt or batch groups. Return article membership per group."""
    assert man['seed'] == SPEC['final_seed'] and man['split'] == 'test'
    all_hashes, docs, intervals = set(), {}, {}
    total = 0
    for (b,c,g), part in zip(SPEC['sizes'], man['ranges'], strict=True):
        assert (b,c,g,total)==tuple(part[q] for q in ('batch','context','groups','offset'))
        assert len(part['hashes'])==b*g
        assert len(set(part['hashes']))==b*g and not (set(part['hashes']) & all_hashes)
        all_hashes.update(part['hashes'])
        for i in range(g):
            start=total + i*b*(c+33)
            end=start+b*(c+33)
            intervals[b,c,i]=(start,end)
            docs[b,c,i]={h for h,a,n in man['articles'] if a < end and start < a+n+1}
            assert docs[b,c,i]
        total+=g*b*(c+33)
    assert total == man['token_count'] and len(all_hashes)==196
    assert len(set(h for h,a,n in man['articles']))==len(man['articles'])
    for (h,a,n),(h2,a2,n2) in zip(man['articles'], man['articles'][1:]):
        assert a+n+1 == a2
    assert man['articles'][0][1] == 0 and sum(n+1 for _,_,n in man['articles'])>=total
    j=read(path('qualshort')/'state.json')['job']
    test_docs={h for h,_,_ in man['articles']}
    for field,name in [('source','train'),('source','validation'),('other_valid','validation'),('map_source','calibration')]:
        prev=read(HERE/'evidence'/j[field]/(name+'.json'))
        assert not test_docs.intersection(a[0] for a in prev['articles'])
    coverage=[]
    seen=set()
    for b,c,g in SPEC['sizes']:
        membership=[docs[b,c,i] for i in range(g)]
        counter=collections.Counter(h for m in membership for h in m)
        start=intervals[b,c,0][0]
        end=intervals[b,c,g-1][1]
        coverage.append(dict(batch=b,context=c,groups=g,rows=b*g,positions=32*b*g,
                 start_offset=start,end_exclusive=end,articles=len(counter),
                 max_groups_per_article=max(counter.values()),shared_with_earlier_shapes=len(set(counter)&seen),
                 groups_touching_multiple_articles=sum(len(m)>1 for m in membership)))
        seen.update(counter)
    assert len(seen)==len(test_docs)
    write('Panel-coverage.csv',coverage)
    return docs

def score(all_groups, names, batch, context, run):
    ret=[]
    for arm in names:
        nl=[]
        correct=n=0
        row=dict(batch=batch, context=context, arm=arm, run=run, groups=len(all_groups))
        for mode in ('teacher','greedy'):
            kv=words=maxkv=maxlog=diff=fallback=bad=0
            guard=[]
            for g in all_groups:
                methods=g[mode]['methods']
                assert set(names)==set(methods)
                x=methods[arm]
                ref=methods['native']
                ids=np.asarray(x['ids'])
                labels=np.asarray(g['labels'])
                assert ids.shape==labels.shape and ids.shape[1]==32
                assert ids.min()>=0 and ids.max()<49152
                if mode=='teacher':
                    n+=ids.size
                    losses=np.asarray(x['loss'])
                    assert losses.shape==ids.shape and np.isfinite(losses).all()
                    assert x['loss']==ref['loss']
                    count=int(np.sum(labels==ids))
                    assert count==x['correct']
                    correct+=count
                    close(losses.sum(),x['nll_sum'])
                    nl.extend(losses.flat)
                if arm=='native':
                    continue
                count=int((ids!=np.asarray(ref['ids'])).sum())
                assert count==x['id_diff']
                bad+=count
                diff+=x['logit_diff']
                maxlog=max(maxlog,x['max_logit'])
                kv+=x['kv']['words']
                maxkv=max(maxkv,x['kv']['max_abs'])
                words+=x['kv']['total']
                fallback+=x['fallbacks']
                guard.append(x['gap'])
            if arm!='native':
                assert bad==diff==maxlog==kv==maxkv==fallback==0
                assert min(guard)>0
                row.update({mode+'_'+k:v for k,v in dict(
                    id_changes=bad, top1_agreement=1-bad/n,
                    logit_words=n*49152, logit_word_changes=diff, max_abs_logit=maxlog,
                    kv_words=words, kv_word_changes=kv, max_abs_kv=maxkv,
                    fallback_count=fallback, min_guard=min(guard)).items()})
        value=math.fsum(nl)/n
        row.update(positions=n, correct=correct, accuracy=correct/n, mean_nll=value,
                   perplexity=math.exp(value), nll_change=value-ret[0]['mean_nll'] if ret else 0,
                   accuracy_change=correct/n-ret[0]['accuracy'] if ret else 0,
                   perplexity_change=math.exp(value)-ret[0]['perplexity'] if ret else 0)
        ret.append(row)
    return ret

def quality():
    rows=[]; combined=[]; references={}; man=None
    for key,(b,c,g) in zip(QKEY,SPEC['sizes'], strict=True):
        j,r=verify(key)
        local=read(path(key)/'test.json')
        assert canonical(local)==r['manifest_digest']
        assert man is None or man==local
        man=local
        assert (b,c)==(r['b'],r['c'])==tuple(j['workload'])
        p=path(key)/'trajectories.json'
        assert digest(p)==r['trajectories_sha']
        groups=read(p)
        assert [x['group'] for x in groups]==list(range(g))
        assert [x['greedy']['methods']['native']['ids'] for x in groups]==r['generated']
        references[b,c]=r['generated']
        assert j['names']==SPEC['names']
        current=score(groups,j['names'],b,c,REG[key]['run'])
        for row in current:
            s=r['summary'][row['arm']]
            assert row['positions']==b*g*32==s['n'] and row['correct']==s['correct']
            for field in ('accuracy','perplexity'):
                close(s[field],row[field])
            close(s['nll'],row['mean_nll'])
            if row['arm']!='native':
                for mode in ('teacher','greedy'):
                    assert row[mode+'_kv_words']==s[mode]['kv_words']==g*b*(c+32)*192*2048
        rows.extend(current)
        combined.extend(groups)
    docs=overlap(man)
    pooled=score(combined,SPEC['names'],'all','all','Q1+Q2+Q3')
    assert all(r['positions']==6272 for r in pooled)
    assert len(set(x['prompt_sha'] for x in combined))==91
    write('Quality.csv',rows+pooled)
    print('Quality',pooled[0],'per evaluated method and track',pooled[1]['teacher_kv_words'],'KV words')
    j,edge=verify('edges')
    out=[]
    assert edge['metrics']==dict(guard_checks=160,requests=45,forced_fallbacks=15,mismatch=0)
    for case in edge['cases']:
        assert set(np.asarray(case['tie_id']).flat)=={0}
        assert [t['mode'] for t in case['trials']]==['miss','reject','resume']
        for t in case['trials']:
            assert t['fallbacks']==t['expected']==int(t['mode']=='reject')
            assert t['id_diff']==t['last_logit_diff']==t['kv']['words']==0
            if t['mode']=='miss':
                assert not t['hits']
            out.append(dict(batch=case['b'],context=case['c'],arm=case['method'],
                            run=REG['edges']['run'],**{k:v for k,v in t.items() if k!='kv'},
                            live_kv_words=t['kv']['total'],kv_changes=t['kv']['words']))
    assert len(out)==45 and len({(x['batch'],x['context'],x['arm']) for x in out})==15
    write('Stress.csv',out)
    print('Stress',len(out),'requests,',sum(x['live_kv_words'] for x in out),'KV words')
    return references, docs

def pct_ci(x):
    return np.quantile(x,[.025,.975,.05/30,1-.05/30])

def bootstrap(gain,draw):
    # Median of the interleaved pairs. A selected group always brings both
    # runs in opposite orders. Keep the resampling order across methods.
    med=np.empty(len(draw))
    for start in range(0,len(draw),2000):
        sel=draw[start:start+2000]
        med[start:start+len(sel)] = np.median(gain[sel].reshape(len(sel),-1),axis=1)
    return med

def jackknife(gain, docsets):
    masks = {tuple(i for i,ds in enumerate(docsets) if h not in ds)
             for h in set().union(*docsets)}
    assert all(masks)
    return [float(np.median(gain[list(mask)])) for mask in masks]

def moves(z):
    if all(x is None for x in z):
        return ''
    assert all(isinstance(x,(int,float)) for x in z)
    return sum(z)/len(z)

def replay_schedule(records, names, n, seed):
    """Independently replay the two-pass group order and arm rotations."""
    gen=random.Random(seed)
    ids=list(range(n))
    gen.shuffle(ids)
    base=[]
    m=len(names)
    assert m==7 and n%m==0
    for i,group in enumerate(ids):
        if i%m==0:
            cycle=list(names)
            gen.shuffle(cycle)
        shift=(2*(i%m))%m
        base.append((group,0,cycle[shift:]+cycle[:shift]))
    backwards=base.copy()
    gen.shuffle(backwards)
    expected=base+[(g,1,list(reversed(v))) for g,_,v in backwards]
    assert expected==[(p['group'],p['repeat'],p['order']) for p in records]

def time_checks(references,docs):
    with open(HERE/'Latency.csv') as inf:
        lat={(x['code'],int(x['batch']),int(x['context']),x['endpoint'],x['arm'],x['reference']):x
             for x in csv.DictReader(inf)}
    effects=[]; runtime=[]; work=[]; by_arm=collections.defaultdict(list)
    simple=[]
    leave_out=[]; articles=sorted(set().union(*docs.values()))
    for coh,key in KEY.items():
        if key not in REG:
            continue
        j,r=verify(key)
        code=REG[key]['record'][0]
        assert j['isolate'] and j['cohort']==coh and j['names']==SPEC['cohorts'][coh]
        assert r['metrics']['pairs']==364 and r['metrics']['mismatch']==r['metrics']['fallbacks']==0
        assert j['repeats']==[2,2]
        arms=j['names']
        for idx,(b,c,g) in enumerate(SPEC['sizes']):
            token=f'b{b}c{c}'
            loc=j['references'][token]
            qa=QKEY[idx]
            assert loc['run']==REG[qa]['run'] and loc['commit']==read(path(qa)/'state.json')['commit']
            records=read(path(key)/(token+'.json'))
            assert len(records)==4*g
            for z in records:
                assert set(z['order'])==set(arms)==set(z['timings'])
                for arm,obs in z['timings'].items():
                    assert obs['ids']==references[b,c][z['group']] and not obs['fallbacks'] and not obs['mismatch']
                    if z['endpoint']=='ms':
                        close(obs['ms'],(obs['request_ms']-obs['prefill_ms'])/32)
            docsets=[docs[b,c,i] for i in range(g)]
            for phase,e in enumerate(['request_ms','ms']):
                endpoint='full_request' if phase==0 else 'decode_step'
                trials=[row for row in records if row['endpoint']==e]
                replay_schedule(trials,arms,g,j['seed']+100*idx+phase)
                pairs=sorted(trials,key=lambda z:(z['group'],z['repeat']))
                assert len(pairs)==2*g
                assert all(p['group']==i//2 and p['repeat']==i%2 for i,p in enumerate(pairs))
                assert all(pairs[i]['order']==pairs[i+1]['order'][::-1] for i in range(0,len(pairs),2))
                counts=np.array([[sum(z['order'][s]==k for z in pairs) for s in range(len(arms))] for k in arms])
                assert counts.max()==counts.min()
                def observations(arm,metric):
                    return [z['timings'][arm][metric] for z in pairs]
                times={k:np.asarray(observations(k,e)).reshape(g,2) for k in arms}
                if phase==0:
                    run_rows={}
                    for k,x in times.items():
                        # Wave counts are diagnostics only. A complete four-row
                        # request may have no single pipeline counter.
                        rr=dict(cohort=coh,run=REG[key]['run'],batch=b,context=c,groups=g,arm=k,
                                request_ms=float(np.median(x)),request_p95_ms=float(np.percentile(x,95)),
                                mean_waves=moves(observations(k,'waves')),
                                mean_revisions=moves(observations(k,'revisions')),
                                mean_restores=moves(observations(k,'restores')),
                                fallbacks=sum(observations(k,'fallbacks')))
                        for ref in ('native','incumbent'):
                            if k==ref:
                                rr['request_pct_vs_'+ref]=0.
                            else:
                                rr['request_pct_vs_'+ref]=float(lat[code,b,c,endpoint,k,ref]['paired_pct_saved'])
                        run_rows[k]=rr
                else:
                    for k,x in times.items():
                        rr=run_rows[k]
                        rr.update(step_ms=np.median(x),step_p95_ms=np.percentile(x,95),
                                  split_prefill_ms=np.median(observations(k,'prefill_ms')),
                                  step_fallbacks=sum(observations(k,'fallbacks')))
                        for ref in ('native','incumbent'):
                            rr['step_pct_vs_'+ref]=0. if k==ref else float(lat[code,b,c,endpoint,k,ref]['paired_pct_saved'])
                        runtime.append(rr)
                draw=np.random.default_rng(20261215+idx*2+phase).integers(g,size=(N_BOOT,g))
                # Control screen. Both cheap policy choices are secondary
                # comparisons and are not eligible to change the frozen five.
                for k,base in [('incumbent','native'),('nearest' if coh=='A' else 'frequency','incumbent')]:
                    x=times[k]; y=times[base]
                    source=lat[code,b,c,endpoint,k,base]
                    gain=100*(1.-x/y)
                    ctrlboot=bootstrap(gain,draw)
                    ctrl_lo,ctrl_hi=np.quantile(ctrlboot,[.05/12,1-.05/12])
                    omitted=jackknife(gain,docsets)
                    simple.append(dict(cohort=coh,**source,
                               balanced_pct=np.median(100*(1-x.mean(axis=1)/y.mean(axis=1))),
                               min_omit_pct=min(omitted),max_omit_pct=max(omitted),
                               six_low=ctrl_lo if base=='incumbent' else '',
                               six_high=ctrl_hi if base=='incumbent' else ''))
                for k,(batch,control,name) in METHODS.items():
                    if batch!=coh:
                        continue
                    assert REG[key]['parents'][k]==control
                    for typ,base in [('original','native'),('ablation',control),('optimized','incumbent')]:
                        source=lat[code,b,c,endpoint,k,base]
                        x=times[k]; y=times[base]
                        delta=y-x
                        gain=100*(1-x/y)
                        pos=np.asarray([z['order'].index(k)<z['order'].index(base) for z in pairs]).reshape(g,2)
                        if typ=='ablation' and phase==0:
                            counters=['waves','revisions'] if b==1 else ['revisions','restores']
                            z=dict(arm=k,control=base,cohort=coh,batch=b,context=c,run=REG[key]['run'],groups=g)
                            mask=np.ones(g,dtype=bool)
                            for counter in counters:
                                cur=np.asarray(observations(k,counter)).reshape(g,2)
                                ctrl=np.asarray(observations(base,counter)).reshape(g,2)
                                assert np.array_equal(cur[:,0],cur[:,1]) and np.array_equal(ctrl[:,0],ctrl[:,1])
                                dif=cur[:,0]-ctrl[:,0]
                                mask &= (dif==0)
                                z.update({counter+'_candidate':cur[:,0].sum(),
                                          counter+'_control':ctrl[:,0].sum(),
                                          counter+'_fewer_groups':int((dif<0).sum()),
                                          counter+'_more_groups':int((dif>0).sum())})
                            z['unchanged_counter_groups']=int(mask.sum())
                            z['median_pct_unchanged_counts']=np.median(gain[mask]) if mask.any() else ''
                            z['median_pct_changed_counts']=np.median(gain[~mask]) if (~mask).any() else ''
                            work.append(z)
                        agg=np.median(gain)
                        close(agg,float(source['paired_pct_saved']))
                        close(np.median(x),float(source['arm_median_ms']))
                        close(np.median(y),float(source['reference_median_ms']))
                        close(np.median(delta),float(source['paired_ms_saved']))
                        close(np.median(gain[pos]),float(source['pct_when_first']))
                        close(np.median(gain[~pos]),float(source['pct_when_second']))
                        boot=bootstrap(gain,draw)
                        lo,hi,adjlo,adjhi=pct_ci(boot)
                        removed=jackknife(gain,docsets)
                        loo=[np.median(np.delete(gain,i,axis=0)) for i in range(g)]
                        balanced=np.median(100*(1-x.mean(axis=1)/y.mean(axis=1)))
                        row=dict(idea=name,contrast=typ,**source,
                                 observations_per_slot=counts.min(),articles_touched=len(set().union(*docsets)),
                                 bootstrap50k_lo=lo,bootstrap50k_hi=hi,
                                 family15_lo=adjlo,family15_hi=adjhi,
                                 family15_verdict=('faster' if adjlo>0 else 'slower' if adjhi<0 else 'uncertain'),
                                 order_balanced_pct_saved=balanced,median_pair_pct_first_repeat=np.median(gain[:,0]),
                                 median_pair_pct_second_repeat=np.median(gain[:,1]),
                                 leave_group_min=min(loo),leave_group_max=max(loo),
                                 leave_article_min=min(removed),leave_article_max=max(removed))
                        effects.append(row)
                        by_arm[(k,typ,endpoint)].append((agg,boot,balanced,gain))
    if not effects:
        return
    ranking=[]
    for k,(coh,control,name) in METHODS.items():
        if KEY[coh] not in REG:
            continue
        row=dict(arm=k,idea=name,cohort=coh,control=control,run=REG[KEY[coh]]['run'])
        for typ in ('original','ablation','optimized'):
            for endpoint in ('full_request','decode_step'):
                cols=by_arm[k,typ,endpoint]
                assert len(cols)==3
                pts=np.array([v[0] for v in cols])
                samples=np.mean([v[1] for v in cols],axis=0)
                lo,hi=np.quantile(samples,[.025,.975])
                a,b=np.quantile(samples,[.005,.995])
                tag=('request' if endpoint=='full_request' else 'step')+'_vs_'+typ
                # A cross-boundary article can touch more than one workload.
                # Omit every intersecting group simultaneously, then rerank.
                loo=[]
                for article in articles:
                    remain=[]; values=[]
                    for (bb,cc,gg),t in zip(SPEC['sizes'],cols,strict=True):
                        ids=[i for i in range(gg) if article not in docs[bb,cc,i]]
                        assert ids
                        remain.append(len(ids))
                        values.append(float(np.median(t[3][ids])))
                    average=float(np.mean(values))
                    loo.append(average)
                    leave_out.append(dict(arm=k,cohort=coh,endpoint=endpoint,contrast=typ,article_sha=article,
                       remaining_short=remain[0],remaining_long=remain[1],remaining_batches=remain[2],
                       short_pct=values[0],long_pct=values[1],batch_pct=values[2],mean_pct=average))
                row[tag+'_omit_article_low']=min(loo)
                row[tag+'_omit_article_high']=max(loo)
                row.update({tag+'_'+key:val for key,val in [
                    ('pct',np.mean(pts)),('low',lo),('high',hi),
                    ('family5_low',a),('family5_high',b),
                    ('equalized_order_pct',np.mean([v[2] for v in cols])),
                    ('leave_shape_min',min(np.delete(pts,i).mean() for i in range(3))),
                    ('leave_shape_max',max(np.delete(pts,i).mean() for i in range(3)))]})
        ranking.append(row)
    ranking.sort(key=lambda t:-t['request_vs_original_pct'])
    ranking=[dict(rank=i+1,**row) for i,row in enumerate(ranking)]
    ids={row['arm']:row['rank'] for row in ranking}
    effects.sort(key=lambda row:(ids[row['arm']],row['endpoint']!='full_request',row['contrast'],
                                 AB.index((int(row['batch']),int(row['context'])))))
    write('Ablation-work.csv',work)
    write('Controls.csv',simple)
    grouped=collections.defaultdict(list)
    for record in leave_out:
        grouped[record['endpoint'],record['contrast'],record['article_sha']].append(record)
    for group in grouped.values():
        for i,record in enumerate(sorted(group,key=lambda x:-x['mean_pct'])):
            record['rank']=i+1
    write('Article-sensitivity.csv',leave_out)
    write('Ranking.csv',ranking)
    write('Five-methods.csv',effects)
    write('Implementations.csv',runtime)
    print(f'{len(runtime)} timings by arm, {len(effects)} paired comparisons, {len(ranking)} methods')
    for row in ranking:
        print(row['arm'],[(t,round(row['request_vs_'+t+'_pct'],4)) for t in ('original','ablation','optimized')])

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    refs,docs=quality()
    time_checks(refs,docs)
