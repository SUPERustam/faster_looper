"""Frozen choices for the comparison with the untouched original four passes."""
from pathlib import Path
import torch,hashlib
from ledger import read
from tracebank import ROOT
import int8_head,row_lists,kernel_head,third

def validate_spec(job):
    path=Path(__file__).with_name('Frozen.json')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==job['freeze_hash']
    spec=read(path)
    for k in ('seed','final_seed','shapes','sizes','cohorts','rank','ridge','landmarks','scale','map_source','map_hash',
              'packed_source','packed_hash','layout','list_source','list_hash','rows'):
        assert job[k]==spec[k],k
    assert job['names']==spec['names'] or job['names'] in spec['cohorts'].values()
    return spec

def build(m,b,c,k,job):
    validate_spec(job)
    if k in ('nearest','margin'):
        return int8_head.build(m,b,c,k,job)
    if k in ('mass','frequency','leverage'):
        return row_lists.build(m,b,c,k,job)
    if k in ('vote','direct'):
        return kernel_head.build(m,b,c,k,job)
    assert k in ('full','isotropic','rivals')
    path=ROOT/job['map_source']/'maps.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==job['map_hash']
    A=torch.load(path,weights_only=True,map_location='cpu')[k].cuda()
    assert torch.isfinite(A).all() and A.dtype==torch.float64 and A.size()==(2048,2048)
    return third.make_head(m,b,A,job['scale'])
