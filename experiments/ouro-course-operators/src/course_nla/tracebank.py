"""Hash-checked access to calibration and validation. No test data."""
import hashlib, time
from pathlib import Path
import torch
from ledger import read
ROOT=Path('/opt/search-photo/rkhamatyarov/ouro-course-nla/jobs')
SHAPES=((1,512),(1,8192),(4,512))

def now():
    torch.cuda.synchronize()
    return time.perf_counter()*1000

def load(job,name):
    root=ROOT/job['source']
    state=read(root/'state.json')
    assert state['status']=='complete' and state['commit']==job['source_commit']
    idx=read(root/'result.json')
    assert not any(idx['metrics'][k] for k in ('mismatch','kv_changes','logit_changes','fallbacks'))
    item=next(f for f in idx['files'] if f['file']==name)
    path=root/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    return torch.load(path,weights_only=True,map_location='cuda')

def bank(job,split):
    assert split in ('train','validation')
    return {(b,c):load(job,f'h_{split}_{b}_{c}.pt') for b,c in SHAPES}

def flat(data,key):
    return torch.cat([d[key].flatten(0,1) for d in data.values()])

def qstats(t):
    x=t.flatten().double()
    return dict(mean=x.mean().item(),median=x.quantile(.5).item(),p95=x.quantile(.95).item(),
                maximum=x.amax().item(),minimum=x.amin().item(),n=x.numel())

def rsvd_right(x,r,extra=16,power=2):
    # Randomized range finder on a tall list of row vectors.
    n=x.shape[1];width=min(min(x.shape),r+extra)
    omega=torch.randn((n,width),device=x.device,dtype=x.dtype)
    q=torch.linalg.qr(x@omega,mode='reduced').Q
    for _ in range(power):
        z=torch.linalg.qr(x.T@q,mode='reduced').Q
        q=torch.linalg.qr(x@z,mode='reduced').Q
    small=q.T@x
    # Compute right singular vectors of small by QR and small SVD.
    q2,smallr=torch.linalg.qr(small.T,mode='reduced')
    u,s,_=torch.linalg.svd(smallr,full_matrices=False)
    return (q2@u[:,:r]).contiguous(),s
