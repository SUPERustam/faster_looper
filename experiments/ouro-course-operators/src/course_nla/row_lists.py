"""Prepacked BF16 vocab subset for draft waves only."""
import hashlib
import torch
from ledger import read
from tracebank import ROOT

def build(m,b,c,name,job):
    path=ROOT/job['list_source']/'orders.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==job['list_hash']
    order=read(path)[name]
    ids=torch.tensor(sorted(order[:job['rows']]),device='cuda',dtype=torch.long)
    assert ids.unique().numel()==job['rows']
    W=m.lm_head.weight.index_select(0,ids).contiguous()
    def draft(x,depth):
        assert 3 not in depth
        local=torch.nn.functional.linear(x,W).argmax(-1)
        return torch.index_select(ids,0,local.reshape(-1)).view_as(local)
    return draft,dict(rows=len(ids),extra_bytes=W.numel()*2+ids.numel()*8)
