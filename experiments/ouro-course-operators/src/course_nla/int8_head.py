"""Load the immutable training-only draft head. No changes to the verifier."""
import hashlib
import torch
from rounding import int8
from tracebank import ROOT
from ledger import read

def build(m,b,c,name,job):
    folder=ROOT/job['packed_source']
    path=folder/(name+'.pt')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==job['packed_hash'][name]
    q,s=torch.load(path,weights_only=True,map_location='cuda')
    assert tuple(q.shape)==(49152,2048) and q.dtype==torch.int8
    assert s.dtype==torch.float32 and (s>0).all() and s.isfinite().all()
    def pred(x,depth):
        assert 3 not in depth
        return int8(x,q,s,job['layout']).argmax(-1)
    return pred,read(folder/'result.json')['setup'][name]
