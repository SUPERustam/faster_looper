"""Measure full causal generation with paired prompts, balanced orders and all setup itemized."""
import torch, random, gc, math, time, subprocess, statistics as stats
import numpy as np
from ledger import read, write, OLD, DIR
from fast_ouro import decode, Decoder, forward
from evidence import streams,boot
from sparse import Projected
from fresh import select
from service_schedule import (METHODS,build_schedule,canonical_sha256,
                              clustered_bootstrap,prompt_sha256,
                              validate_schedule,validate_service_records)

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
        target,field=(pool,"prefill") if hasattr(pool,"prefill") else (decode,"write_prefix")
        pre=getattr(target,field)
        def monitor(*args):
            t=now()
            cache=pre(*args)
            split.append(now()-t)
            return cache
        setattr(target,field,monitor)
        try:
            y,cache=pool.request(ids,n)
            gen=y.tolist()
        finally:
            setattr(target,field,pre)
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
                cold_process_peak_mib=cold['raw_peak_mib'],
                peak_process_mib=max(r['raw_peak_mib'] for r in rows),
                peak_private_adjusted_mib=max(r['peak_mib'] for r in rows),
                private_resident_mib=cold['private_resident_mib'],
                mismatch=sum(differences(r) for r in rows),cold_mismatch=differences(cold),
                fallbacks=sum(r['fallbacks'] for r in rows)+cold['fallbacks'],
                ids=sum(len(r['ids'])*len(r['ids'][0]) for r in rows),
                saving={k:deltas(k,'ms') for k in ('reusable','native','projected','witness')},
                total_saving={k:deltas(k,'request_ms') for k in ('reusable','native','projected','witness')})

def occupancy(isolate):
    import os
    pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    entries=[tuple(map(str.strip,row.split(','))) for row in pids.splitlines() if row.strip()]
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    assert [r for r in entries if isolate or r[0]==uuid]==[(uuid,os.environ['OUR_NVML_PID'])],entries
    return pids.splitlines()

def uninterrupted(m,ids,n,mode,pools):
    # No timing hook or device synchronization between prefill and decode.
    torch.cuda.reset_peak_memory_stats()
    start=now()
    fallback=0
    if mode=='native':
        cache=forward(m,ids[:,:-1]).past_key_values
        x=ids[:,-1:]
        outputs=[]
        for _ in range(n):
            x=forward(m,x,cache).logits.argmax(-1)
            outputs.append(x)
        tokens=torch.cat(outputs,1).tolist()
    else:
        dec=pools[mode];before=dec.fallbacks
        y,cache=dec.request(ids,n)
        tokens=y.tolist()
        fallback=dec.fallbacks-before
    elapsed=now()-start
    assert len(cache.key_cache)==96 and all(z.size(2)==ids.shape[1]-1+n for z in cache.key_cache+cache.value_cache)
    assert len(tokens)==ids.size(0) and all(len(row)==n for row in tokens)
    assert isinstance(fallback,int) and fallback>=0
    raw_peak=torch.cuda.max_memory_allocated()/2**20
    assert math.isfinite(raw_peak) and raw_peak>=0
    return dict(ids=tokens,request_ms=elapsed,fallbacks=fallback,raw_peak_mib=raw_peak)

def service(m,tok,rows,job,out,config,b,c,n,modes,pools,footprint,common_model_resident_mib,requests):
    design=config['service_design']
    assert tuple(modes)==METHODS and (b,c)==(1,design['prefix_len'])
    assert len(rows)==design['prompts']==32 and config['requests']==96
    assert design['observations_per_prompt']==3 and design['cycles']==4
    assert design['peak_attribution']=='prewarm_common_then_adjust_private'
    assert n==design['generated_tokens']==32 and design['bootstrap_unit']=='prompt'
    schedule=build_schedule(design['seed'],design['prompts'],design['cycles'],tuple(modes))
    schedule_check=validate_schedule(schedule,design['prompts'],design['cycles'],tuple(modes))
    schedule_hash=canonical_sha256(schedule)
    write(out/'service_schedule.json',dict(config=design,summary=schedule_check,
          sha256=schedule_hash,common_model_resident_mib=common_model_resident_mib,
          peak_attribution='raw process peak plus private residency by arm',requests=schedule))
    request_start=len(requests)
    for scheduled in schedule:
        i=scheduled['request_index']
        ids=prompt(rows,tok,scheduled['prompt_index'],b,c,n)
        prefix_len=int(ids.size(1)-1);seed_len=int(ids.size(1)-prefix_len)
        assert prefix_len==c and seed_len==design['seed_len']==1
        prompt_hash=prompt_sha256(ids[0].tolist())
        pids=occupancy(True)
        trio={}
        for pos,mode in enumerate(scheduled['order']):
            row=uninterrupted(m,ids,n,mode,pools)
            adjustment=sum(v for k,v in footprint.items() if k!=mode)
            peak=row['raw_peak_mib']-adjustment
            row.update(mode=mode,batch=b,context=c,order=pos,method_position=pos,
                repeat=i,request_index=i,prompt_index=scheduled['prompt_index'],
                prompt_sha256=prompt_hash,cycle=scheduled['cycle'],
                permutation_position=scheduled['permutation_position'],
                method_order=scheduled['order'],order_sha256=scheduled['order_sha256'],
                schedule_sha256=schedule_hash,prefix_len=prefix_len,seed_len=seed_len,
                common_model_resident_mib=common_model_resident_mib,
                private_resident_mib=footprint[mode],other_private_resident_mib=adjustment,
                peak_mib=peak,pids=pids)
            trio[mode]=row;requests.append(row)
        write(out/'requests.json',requests)
        print('UNINTERRUPTED',b,c,i,scheduled['cycle'],scheduled['permutation_position'],
              scheduled['prompt_index'],[(k,round(v['request_ms'],3)) for k,v in trio.items()])
    service_records=requests[request_start:]
    log_check=validate_service_records(schedule,service_records,steps=n,
        prefix_len=design['prefix_len'],seed_len=design['seed_len'],batch=b,methods=tuple(modes))
    write(out/'service_validation.json',log_check)
    bootstrap=clustered_bootstrap(service_records,tuple(modes),
        replicates=design['bootstrap_replicates'],seed=design['bootstrap_seed'])
    score={}
    for mode in modes:
        mode_rows=[r for r in service_records if r['mode']==mode]
        native_by_request={r['request_index']:r for r in service_records if r['mode']=='native'}
        ids_changed=sum(int(np.sum(np.array(r['ids'])!=np.array(native_by_request[r['request_index']]['ids'])))
                        for r in mode_rows)
        paired=bootstrap['pairs'][mode]
        score[mode]=dict(request_ms=bootstrap['request_ms'][mode],
                   peak_process_mib=max(r['raw_peak_mib'] for r in mode_rows),
                   peak_private_adjusted_mib=max(r['peak_mib'] for r in mode_rows),
                   private_resident_mib=footprint[mode],
                   common_model_resident_mib=common_model_resident_mib,
                   mismatch=ids_changed,ids=sum(len(r['ids'])*len(r['ids'][0]) for r in mode_rows),
                   fallbacks=sum(r['fallbacks'] for r in mode_rows),
                   saving={k:([0.,0.,0.] if k==mode else paired[k]['saving_pct']) for k in modes},
                   paired_difference_ms={k:([0.,0.,0.] if k==mode else paired[k]['difference_ms']) for k in modes},
                   bootstrap_unit=bootstrap['bootstrap_unit'],bootstrap_prompts=bootstrap['prompts'],
                   observations_per_prompt=bootstrap['observations_per_prompt'],
                   paired_observations=bootstrap['paired_observations'])
    write(out/'service_summary.json',dict(validation=log_check,bootstrap=bootstrap,methods=score))
    return score

def run_generation(m,tok,job,out,run,rows):
    cfg=job['config']; n=cfg['steps'];reps=cfg['repeats']
    modes=['native','reusable','projected','witness']
    rng=random.Random(cfg['seed'])
    records=[];cases=[];requests=[];health=[]
    model_resident_before_mib=torch.cuda.memory_allocated()/2**20
    start=now();decode.pack(m);pack=now()-start
    gate_table_setup_ms=0.
    if not hasattr(m,'gate_table'):
        start=now();m.gate_table=decode.make();gate_table_setup_ms=now()-start
    torch.cuda.synchronize()
    common_model_resident_mib=torch.cuda.memory_allocated()/2**20
    shared_setup_extra_mib=common_model_resident_mib-model_resident_before_mib
    print('one-time packing ms',pack,'shared gate table setup ms',gate_table_setup_ms,
          'common model resident MiB',common_model_resident_mib,
          'shared setup delta MiB',shared_setup_extra_mib)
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
            health.append(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,temperature.gpu,clocks.sm,clocks.mem,power.draw','--format=csv,noheader,nounits'],text=True))
            write(out/'health.json',health)
            ids=prompt(rows,tok,3*(i+1),b,c,n)
            for pos,mode in enumerate(group):
                alloc=torch.cuda.memory_allocated()/2**20
                rec=timed(m,ids,n,mode,pools)
                if i==-1:footprint[mode]=torch.cuda.memory_allocated()/2**20-alloc
                private=footprint[mode]
                adjustment=None if i==-1 else sum(v for k,v in footprint.items() if k!=mode)
                peak=None if adjustment is None else rec['raw_peak_mib']-adjustment
                rec.update(mode=mode,batch=b,context=c,order=pos,repeat=i,
                    common_model_resident_mib=common_model_resident_mib,
                    private_resident_mib=private,other_private_resident_mib=adjustment,
                    peak_mib=peak,peak_attribution_valid=i>=0,pids=pids)
                case.append(rec);records.append(rec)
            del ids
            write(out/'samples.json',records)
            print('PAIR',b,c,i,[(r['mode'],round(r['ms'],4)) for r in case[-len(modes):]])
        ss={mode:summarize(case,mode) for mode in modes}
        print('CASE',b,c,ss[cfg['mode']])
        whole=service(m,tok,rows,job,out,cfg,b,c,n,modes,pools,footprint,
                      common_model_resident_mib,requests)
        cases.append(dict(batch=b,context=c,methods=ss,
            private_resident_by_mode_mib=footprint,
            common_model_resident_mib=common_model_resident_mib,uninterrupted=whole))
        write(out/'cases.json',cases)
        del pools
        run.step(case_num+1,saving=whole[cfg['mode']]['saving']['reusable'][0])
    cand=[case['uninterrupted'][cfg['mode']] for case in cases]
    primary=cases[0]['uninterrupted']
    metrics=dict(saving=stats.median(x['saving']['reusable'][0] for x in cand),
        agreement=1-sum(x['mismatch'] for x in cand)/sum(x['ids'] for x in cand),
        packing_ms=pack,gate_table_setup_ms=gate_table_setup_ms,
        shared_setup_extra_mib=shared_setup_extra_mib,
        common_model_resident_mib=common_model_resident_mib)
    for mode in modes:
        metrics[f'{mode}_request_ms']=primary[mode]['request_ms'][0]
        metrics[f'{mode}_peak_process_mib']=primary[mode]['peak_process_mib']
        metrics[f'{mode}_peak_private_adjusted_mib']=primary[mode]['peak_private_adjusted_mib']
        metrics[f'{mode}_private_resident_mib']=primary[mode]['private_resident_mib']
        metrics[f'{mode}_fallbacks']=primary[mode]['fallbacks']
        metrics[f'{mode}_mismatch']=primary[mode]['mismatch']
        metrics[f'{mode}_generated_ids']=primary[mode]['ids']
    return dict(cases=cases,packing_ms=pack,gate_table_setup_ms=gate_table_setup_ms,
          shared_setup_extra_mib=shared_setup_extra_mib,
          common_model_resident_mib=common_model_resident_mib,
          mode=cfg['mode'],metrics=metrics,
          timing='Primary endpoint is warm uninterrupted full-request wall time, including prefill, all 32 decode steps, token transfer, maintenance and fallback. Each prompt is prepared before timing; the timed region has no hook or synchronization between prefix construction and decode. Paired intervals resample 32 prompt clusters and retain each prompt’s three observations. Peak reporting separates raw process peak, common packed-model residency, and each arm’s private resident allocation; adjusted peak subtracts only other arms’ private residency after shared row_views and gate_table are initialized once.')

def evaluate(m,tok,job,out,run):
    cfg=job['config']
    assert job['isolate'] and cfg['repeats']%2==0 and cfg['requests']%2==0
    origin=DIR/'jobs'/cfg['source_run']
    assert read(origin/'state.json')['status']=='complete'
    for case in read(origin/'result.json')['cases']:
        for name in ('reusable','projected','witness'):
            s=case['scores'][name]
            assert s['max_logit']==s['max_kv']==0 and s['agreement']==1
    rows=panel(tok,cfg)
    if 'service_design' in cfg:
        design=cfg['service_design']
        assert cfg['workloads']==[[1,512]] and cfg['requests']==design['prompts']*design['observations_per_prompt']==96
        assert cfg['requests']==design['cycles']*24
        assert design['cycles']==4 and design['prompts']==len(rows)==32
        assert design['observations_per_prompt']==3 and design['kind']=='all_24_permutations'
        assert design['peak_attribution']=='prewarm_common_then_adjust_private'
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
