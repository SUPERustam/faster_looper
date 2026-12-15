"""Recompute paired medians from raw records and export the decision ledger.

Run with Python 3 and NumPy from the directory containing Registry.json.
Resampling is by prompt/batch group. Split timing and uninterrupted wall
timing are separate experiments. No comparison across different jobs.
"""
from pathlib import Path
import hashlib, json, statistics, csv, math, collections, sys
import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def triple(v):return '/'.join(f'{x:.4f}' for x in v)
def ci(v):return f'{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]'
def stats(X,draw):
    return np.r_[np.median(X),np.quantile(np.median(X[draw].reshape(len(draw),-1),axis=1),[.025,.975])]
def check(A,B):
    assert np.allclose(A,B,atol=2.e-8,rtol=0),(A,B)
def validate(d,reg):
    s=read(d/'state.json')
    assert s['run']==reg['run'] and s['status']=='complete'
    assert s['result_sha']==digest(d/'result.json')
    j=s['job']
    assert hashlib.sha256(json.dumps(j,sort_keys=True,separators=(',',':')).encode()).hexdigest()==s['key']
    assert j['model']=='574fa66cb8bf5abdc979642d01cf2b79b16bfab1' and j['dataset']=='b08601e04326c79dfdd32d625aee71d232d685c3'
    log=(d/('console.log' if (d/'console.log').exists() else 'progress.txt')).read_text()
    assert 'FINISH complete' in log
    steps=[json.loads(line.split('::orx:: ',1)[1]) for line in log.splitlines() if line.startswith('::orx:: ')]
    assert [a['step'] for a in steps if a['phase']=='evaluate']==list(range(j['units']+1))
    result=read(d/'result.json')
    assert all(steps[-1]['m'][n]==v for n,v in result['metrics'].items())
    return s,result

def replay(job,reg,d,r,info,latency,setup,audits):
    names=job['names']
    parents=reg['parents']
    unique=0
    mismatches=0
    blocks=0
    fallback=0
    perarm=collections.defaultdict(list)
    assert job['isolate']
    for ix,case in enumerate(r['cases']):
        b,c=case['b'],case['c']
        mark=dict(info,batch=b,context=c)
        records=read(d/f'b{b}c{c}.json')
        seed=job['seed']+ix
        rng=np.random.default_rng(seed)
        seen={}
        for i,rec in enumerate(records):
            assert sorted(rec['order'])==sorted(names)==sorted(rec['timings'])
            for k,obs in rec['timings'].items():
                assert len(obs['ids'])==b and all(len(row)==32 for row in obs['ids'])
                first=seen.setdefault(rec['group'],obs['ids'])
                if obs['mismatch']==0 and not any(a['mismatch'] for a in rec['timings'].values()):assert first==obs['ids']
                mismatches+=obs['mismatch']
                fallback+=obs['fallbacks']
        unique+=len(seen)*b*32
        blocks+=len(records)
        for k,record in case['setup'].items():
            details=record.get('details',{})
            setup.append(dict(mark,arm=k,shared_model_mib=r['setup']['model_mib'],
                shared_pack_and_lut_ms=(r['setup']['pack_and_lut_ms'] if k!='native' else 0),
                shared_packed_mib=(r['setup']['packed_mib'] if k!='native' else ''),
                native_load_ms=(r['setup'].get('native_load_ms','') if k=='native' else ''),
                private_construction_ms=record['construction_ms'],graph_build_ms=record['capture_ms'],
                arm_resident_increment_mib=record['resident_mib'],arm_build_peak_increment_mib=record['build_peak_mib'],
                first_request_ms=record['first_ms'],first_correct=record['first_correct'],
                max_raw_process_mib=max(x['timings'][k]['raw_peak_mib'] for x in records),
                max_adjusted_mib=max(x['timings'][k]['adjusted_peak_mib'] for x in records),
                details=json.dumps(details,sort_keys=True)))
        for ii,audit in enumerate(case['audits']):
            for k,obs in audit.items():
                ref='native' if 'native' in names else 'incumbent'
                kv=obs.get('kv') or {}
                mismatches+=obs['greedy_mismatch']+obs['logit_diff']+kv.get('words',0)
                audits.append(dict(mark,arm=k,reference=ref,group=ii,positions=32*b,
                    different_ids=obs['greedy_mismatch'],logit_words_changed=obs['logit_diff'],
                    max_abs_logit=obs['max_logit'],kv_words_changed=kv.get('words',''),
                    live_kv_words=kv.get('total',''),max_abs_kv=kv.get('max_abs',''),guard=obs['gap']))
        for endpoint in ['request_ms','ms']:
            raw=[e for e in records if e['endpoint']==endpoint]
            raw.sort(key=lambda i:(i['group'],i['repeat']))
            g=len(seen)
            n=len(raw)//g
            assert [(e['group'],e['repeat']) for e in raw]==[(i,t) for i in range(g) for t in range(n)]
            assert n==job['repeats'][0 if endpoint=='request_ms' else 1]
            assert (n==1 and info['code']=='B5') or all(raw[i]['order']==raw[i+1]['order'][::-1] for i in range(0,len(raw),2))
            counts=np.array([[sum(row['order'][j]==k for row in raw) for j in range(len(names))] for k in names])
            assert counts.max()-counts.min()<=1,counts
            draw=rng.integers(g,size=(20000,g))
            times={k:np.array([row['timings'][k][endpoint] for row in raw]).reshape(g,n) for k in names}
            methods=case['summary'][endpoint]['methods']
            for k,x in times.items():
                assert np.isfinite(x).all() and (x>0).all()
                check(stats(x,draw),methods[k]['ms'])
                for ref,base in times.items():
                    if ref==k:continue
                    gain=100*(1.-x/base)
                    saving=stats(gain,draw);dif=stats(base-x,draw);speed=stats(base/x,draw)
                    reported=methods[k]['vs'][ref]
                    check(saving,reported['pct']);check(dif,reported['diff_ms'])
                    if k in parents and ref==parents[k] and endpoint=='request_ms':
                        perarm[k].append(ci(saving))
                    latency.append(dict(mark,endpoint='full_request' if endpoint=='request_ms' else 'decode_step',
                        arm=k,reference=ref,primary=int(ref=='native'),own_control=int(ref==parents.get(k)),
                        groups=g,blocks=len(raw),repeats=n,arm_median_ms=np.median(x),
                        reference_median_ms=np.median(base),paired_ms_saved=dif[0],ms_low=dif[1],ms_high=dif[2],
                        paired_pct_saved=saving[0],pct_low=saving[1],pct_high=saving[2],speed_ratio=speed[0],
                        ratio_low=speed[1],ratio_high=speed[2],faster_blocks=int((x<base).sum()),
                        pct_when_first=reported['first'],pct_when_second=reported['second'],
                        fallback_count=methods[k]['fallback'],arm_p95=methods[k]['p95']))
    metrics=r['metrics']
    assert (blocks,mismatches,fallback)==(metrics['pairs'],metrics['mismatch'],metrics['fallbacks'])
    return (json.dumps({k+' vs '+parents[k]:v for k,v in perarm.items()}),
        f'{unique} unique greedy positions. {mismatches} mismatches including sampled audits. {fallback} natural timing fallbacks.')

# These are post-screen comparisons. Preregistered sources remain in each plan.
ART = {
    'B1': ('The Work a Verifier Needs §5, FEXIPRO, CertEx','Bound the change from an earlier pass using SVD plus a complementary norm.'),
    'B2': ('FR-Spec, VocabTrim, SpecVocab','Use leverage of square-root probability columns for a fixed draft subset.'),
    'B3': ('Q-DEIM, LoopDAS','Interpolate post-gate changes from selected coordinates of a recurrent MLP.'),
    'B4': ('ResidualQuant, DLA, SinkState','Refresh joint key/value differences by streaming SVD while keeping a BF16 test.'),
    'B6': ('The Work a Verifier Needs §5, FEXIPRO, Optimus Maximus','Intersect group certificates with simultaneous draft eligibility and real witnesses.'),
    'B7': ('Reduced rank ridge, Tuned Lens, Fisher-weighted SVD, OQER','Fit a third-to-fourth residual, optionally weighted by competing final rows.'),
    'B8': ('Krylov recycling, Kernel Ridge Attention, HyFlash','Use a shifted kernel on known within-prompt early/final residuals for verified drafting.'),
    'B9': ('Fast QR updating, Tuned Lens','Update a regression only when the verified successor state becomes available.'),
    'B11': ('QuIP, LoopQuant, OPQSpec','Protect low-margin early successes under triangular rounding on non-emitting waves.'),
    'B12': ('Equilibration, NyoomFloat12, Page Parcels','Check dyadic equilibration to lower the exception rate of reversible BF16 packing.'),
    'B13': ('Krylov recycling and QR updates','Repeat two previously fixed predictor families on new validation groups.'),
    'B14': ('The Work a Verifier Needs §§2–3 and OQER','Price a sufficient score gap test on an INT8 residual after low-rank projection.'),
    'B19': ('Q-DEIM, OWQ, Align Then Correct','Interpolate residual scores from a pivoted subset of draft activation coordinates.'),
    'B20': ('LEASE, certified attention','Project score changes across two changing KV banks and test BF16 rounding bins.'),
}
for repeat,parent in [('B5','B2'),('B10','B7'),('B15','B11'),('B16','B8'),('B17','B12'),('B18','B14')]:
    ART[repeat]=ART[parent]

def main():
    if not __debug__:raise RuntimeError('Enable assertions for ledger checks')
    reg=read(HERE/'Registry.json')
    ledger=[];latency=[];setup=[];audits=[]
    checked={}
    for key,node in reg.items():
        p=HERE/'evidence'/node['run']
        s,r=validate(p,node)
        checked[key]=s
        j=s['job']
        code,title,precedent,size,decision,src,kind=(node['record']+[None]*7)[:7]
        core=dict(code=code,run=s['run'],experiment_id=node['exp'],commit=s['commit'])
        speed='Not timed end to end'
        quality='Offline screen only. No quality claim.'
        met=r['metrics'].copy()
        if key=='prefixvalid':
            for field in ('kernel','qr'):
                met[field+'_nearest_extra']=sum(sum(a['checks']['nearest']['waves_delta']) for a in r[field]['cases'])
            met.pop('nearest_extra')
        if kind=='live':
            speed,quality=replay(j,node,p,r,core,latency,setup,audits)
        elif kind=='quality':
            a=r['summary']['native']
            quality=(f'{a["correct"]} correct of {a["n"]}, perplexity {a["perplexity"]:.7f}, accuracy {a["accuracy"]:.7f}. '
                     f'ID, logit and live KV differences {met["disagreements"]}, largest absolute mean loss change {met["max_delta"]}, fallbacks {met["fallbacks"]}.')
        elif kind=='stress':
            quality=f'{met["guard_checks"]} guard checks, {met["requests"]} requests, {met["forced_fallbacks"]} forced fallback events and {met["mismatch"]} mismatches.'
        elif kind=='reference':
            quality=f'{met["audited"]} groups. ID {met["mismatch"]}, score {met["logit_changes"]}, KV {met["kv_changes"]} differences. Fallbacks {met["fallbacks"]}.'
        elif key in ('intbound','certprice','tailkv','expeq','packexec','kv1','ff1'):
            quality='Component agreement or disagreement only. See numerical diagnostics.'
        cited=j.get('prior') or (checked[src]['job'].get('prior',[]) if src else [])
        closest,change=ART.get(code,('Reference and matched checks','No new algorithm claimed for this control or measurement.'))
        def effects(reference):
            data=collections.defaultdict(list)
            for x in latency:
                if x['run']==s['run'] and x['reference']==reference and x['endpoint']=='full_request':
                    data[x['arm']].append(ci([x['paired_pct_saved'],x['pct_low'],x['pct_high']]))
            return json.dumps(data) if data else ''
        ledger.append(dict(core,idea=title,kind=kind or 'screen',question=j['question'],
            operator_and_method=code+' in Hypotheses.md',closest_repository=precedent,
            closest_published=closest,difference=change,papers=' | '.join(cited),novelty=('Shared benchmark or control. No algorithm claim.' if code[0] in 'RQT' else 'Provisional application. See Hypotheses.md and Novelty.md.'),
            comparison=j['control'],rejection_rule=j['falsify'],evidence_size=size,numerical_diagnostics=json.dumps(met,sort_keys=True),
            paired_request_pct_vs_original=effects('native'),paired_request_pct_vs_fused=effects('incumbent'),
            paired_request_pct_vs_own_control=speed,quality=quality,decision=decision,
            physical_gpu=s['gpu']['index'],elapsed_s=s['ended']-s['started'],runner_last_peak_mib=s['peak_mib'],
            max_recorded_timing_peak_mib=max((x['max_raw_process_mib'] for x in setup if x['run']==s['run']),default=''),
            result_digest=s['result_sha'],data_root='evidence/'+s['run'],branch=node['branch']))
    write('Ledger.csv',ledger);write('Latency.csv',latency);write('Setup.csv',setup);write('Timing-audits.csv',audits);write('Validation-audits.csv',[x for x in audits if x['code'] not in ('T1','T2')])
    print(f'{len(ledger)} hash-checked experiments, {len(latency)} pairwise estimates, {len(setup)} build records, {len(audits)} matched audit rows.')

if __name__=='__main__':main()
