"""Induced failure/repair checks outside timing. Only validation input is used."""
import gc,torch
from pathlib import Path
import frozen
from frozen_quality import pilot_model,check_original,trace_original
from original import create
from fused_guard import check_device_guard
from fast_ouro import decode
from panels import kv_stats
from tracebank import load,now

def evaluate(m,tok,job,out,step):
    frozen.validate_spec(job)
    original,_=pilot_model(Path('/tmp/Ouro-1.4B'),'cuda',torch.bfloat16)
    check_original(m,original)
    t=now()
    decode.pack(m);m.gate_table=decode.make()
    pack=now()-t
    guard=check_device_guard()
    assert guard==160
    # Native BF16 readout tie: exact zero and two values that round together.
    v=torch.tensor([[0.,-0.,0.],[1.,1.+2.**-9,-1.],[1.,1.+2.**-6,-1.]],device='cuda').bfloat16()
    assert v.argmax(1).tolist()==[0,0,1]
    step()
    results=[]
    for b,c in job['shapes']:
        source=load(job['evaluation_source'],f'h_validation_{b}_{c}.pt')
        ids=source['input'][:b,:c+1].contiguous()
        ref,known=trace_original(original,ids,c)
        step()
        for k in job['check_names']:
            gc.collect();torch.cuda.empty_cache()
            before=torch.cuda.memory_allocated()/2**20
            torch.cuda.reset_peak_memory_stats()
            t=now()
            arm,info=create(m,b,c,32,job,k,frozen)
            prep=now()-t
            t=now();arm.warm(c,32);graph=now()-t
            peak=torch.cuda.max_memory_allocated()/2**20
            resident=torch.cuda.memory_allocated()/2**20
            z=torch.zeros((b,1,2048),dtype=torch.bfloat16,device='cuda')
            # Check deterministic tie handling within the retained support.
            ta=arm.draft(z,(2,));tb=arm.draft(z,(2,))
            assert torch.equal(ta,tb) and 0<=int(ta.min()) and int(ta.max())<49152
            if k!='leverage':assert int(ta.max())==0
            stats=[]
            for mode in ('miss','reject','resume'):
                arm.force_reject=(mode=='reject')
                arm.force_miss=(mode=='miss')
                if mode!='resume':arm.slab.fill_(float('nan'))
                failures=arm.fallbacks
                torch.cuda.reset_peak_memory_stats()
                t0=now()
                gen,cache=arm.request(ids,32)
                elapsed=now()-t0
                req_peak=torch.cuda.max_memory_allocated()/2**20
                actual=arm.fallbacks-failures
                rec=dict(mode=mode,wall_ms=elapsed,fallbacks=actual,expected=int(mode=='reject'),
                   id_diff=int((gen!=ref.argmax(-1)).sum()),
                   last_logit_diff=int((arm.last_logits.float().view(torch.int32)!=ref[:,-1:].float().view(torch.int32)).sum()),
                   kv=kv_stats(known,cache),req_increment_mib=req_peak-before,
                   hits=arm.last_hits,revisions=arm.last_revision)
                stats.append(rec)
                del gen,cache
                step()
            print('STRESS',b,c,k,[(x['mode'],x['fallbacks'],x['id_diff'],x['kv']['words']) for x in stats])
            results.append(dict(b=b,c=c,method=k,tie_id=ta.tolist(),trials=stats,setup=dict(
                   preparation_ms=prep,capture_ms=graph,resident_increment_mib=resident-before,build_peak_increment_mib=peak-before)))
            del arm,ta,tb
        del ref,known,source
    tests=[x for r in results for x in r['trials']]
    return dict(cases=results,pack_ms=pack,metrics=dict(guard_checks=guard,requests=len(tests),
            forced_fallbacks=sum(x['fallbacks'] for x in tests),
            mismatch=sum(x['id_diff']+x['last_logit_diff']+x['kv']['words']+int(x['fallbacks']!=x['expected']) for x in tests)),
            scope='Separate injected tests on one validation group per shape. Poison storage before forced misses and rejections. Compare all returned greedy IDs, last score vector and complete live cache with original, including first request after rejection. Unpaired component and stress timings are diagnostic only.')
