"""Third-depth corrections with the same unmodified verifier as the incumbent."""
import hashlib
import torch
from calibration import positions
from rival_map import gram,metric,fit,contracted
from tracebank import now,bank,ROOT
from ledger import read,write
from policy import check

def prepare(m,tok,job,out,step):
    global maps
    tr,cal=positions(m,tok,job,out,step)
    t=now()
    C=metric(tr[:,3],m.lm_head.weight,job['floor'])
    # Replay the calibration sequence so that randomized SVD sees the same
    # start as the preregistered slice of the screen.
    for _ in range(6):
        torch.randn(2048,job['rank']+24,dtype=torch.double,device='cuda')
    G,H=gram(tr,[2],job['ridge'])
    maps,diag=fit(G,H,C,job['rank'])
    fit_ms=now()-t
    p=out/'maps.pt'
    torch.save({k:x.cpu() for k,x in maps.items()},p)
    return dict(data=cal,fit_ms=fit_ms,diagnostics=diag,sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def make_head(m,b,A,scale):
    W=m.lm_head.weight
    if b==4:
        changed=contracted(W,A,scale)
        def pred(x,depth):
            assert len(depth)==1 and 3 not in depth
            return torch.nn.functional.linear(x,changed if depth[0]==2 else W).argmax(-1)
    else:
        changed=(torch.eye(2048,dtype=A.dtype,device=A.device)+scale*A).bfloat16().contiguous()
        def pred(x,depth):
            assert 3 not in depth
            if 2 in depth:
                idx=depth.index(2)
                z=x[idx:idx+1]@changed
                if len(depth)==1:x=z
                else:x=torch.cat([v for v in (x[:idx],z,x[idx+1:]) if len(v)])
            return torch.nn.functional.linear(x,W).argmax(-1)
    return pred,dict(scalar=scale,extra_bytes=changed.numel()*changed.element_size(),folded=b==4)

def build(m,b,c,name,job):
    return make_head(m,b,maps[name],job['scale'][name])
