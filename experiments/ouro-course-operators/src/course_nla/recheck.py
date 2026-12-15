"""Confirm frozen selectors on disjoint validation traces with the same causal delays."""
import torch
from ledger import read
from tracebank import ROOT
import prefix_krylov,orthogonal

def evaluate(m,tok,job,out,step):
    fresh={**job,**job['evaluation_source']}
    a=prefix_krylov.evaluate(m,tok,fresh,out,step)
    qr_job={**job,'ridge':job['qr_penalty']}
    b=orthogonal.evaluate(m,tok,qr_job,out,step)
    timing=read(ROOT/job['timing_source']/'result.json')
    stats=[]
    for cgcase,qrcase,timecase in zip(a['cases'],b['cases'],timing['cases']):
        key=(cgcase['b'],cgcase['c'])
        assert key==(qrcase['b'],qrcase['c'])==(timecase['b'],timecase['c'])
        checks={**cgcase['checks'],**qrcase['checks']}
        base=timecase['summary']['ms']['methods']['incumbent']['ms'][0]*32
        raw=sum(x[0] for x in checks['direct']['raw'])
        delta={k:sum(r['waves_delta']) for k,r in checks.items()}
        headroom={k:-v/raw*base for k,v in delta.items()}
        stats.append(dict(b=key[0],c=key[1],waves=raw,delta=delta,reference_decode_ms=base,
                          estimated_ms_per_request=headroom))
        print('CONFIRM',key,'wave deltas',delta,'estimated pre-overhead ms',headroom)
    return dict(cases=stats,kernel=a,qr=b,metrics={**a['metrics'],**b['metrics']},
                limitations='Optimistic model only. Wave costs vary. Microdiagnostics have different batching and cannot be subtracted as actual wall time. No test data accessed.')
