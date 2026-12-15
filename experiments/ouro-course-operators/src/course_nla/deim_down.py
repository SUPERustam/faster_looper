"""Cross-depth Q-DEIM on the *post-gate* vector, preserving four-pass states."""
import torch,scipy.linalg
from tracebank import now,load,rsvd_right,qstats

def delta(y):
    return (y[:,1:].double()-y[:,:-1].double()).flatten(0,1)

def error(approx,target,ref):
    a=approx.bfloat16()
    relative=(a.double()-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1.e-30)
    words=a.view(torch.int16)!=target.view(torch.int16)
    return dict(relative=qstats(relative),wrong_fraction=words.double().mean().item(),
                exact_rows=(~words.any(1)).sum().item(),peak=(a.double()-ref).abs().amax().item())

def run(layer,X,T,r):
    def gated(x):
        return layer.act_fn(layer.gate_proj(x))*layer.up_proj(x)
    w=layer.down_proj.weight.double()
    tr=gated(X)
    val=gated(T)
    dt=delta(tr);dv=delta(val)
    # Check an independent one-row replay for finite-precision shape effects.
    sample=T[:4].flatten(0,1)
    replay=torch.cat([layer(xx) for xx in sample.split(1)])
    drift=(replay!=layer(sample)).sum().item()
    y=layer.down_proj(val)
    next_y=y[:,1:].flatten(0,1).contiguous()
    prev=y[:,:-1].flatten(0,1).double()
    ref=next_y.double()
    start=now()
    V,s=rsvd_right(dt,r)
    piv=scipy.linalg.qr(V.T.cpu().numpy(),mode='economic',pivoting=True)[2]
    selected=torch.as_tensor(piv[:r].copy(),device=V.device,dtype=torch.long)
    A=V[selected]
    # Precontract ID coefficients and the original projection. No online solve.
    C=torch.linalg.solve(A.T,V.T@w.T)
    offline=now()-start
    approx=prev+dv[:,selected]@C
    vals,ix=dv.abs().topk(r,dim=1)
    sparse=torch.zeros_like(dv).scatter_(1,ix,dv.gather(1,ix))
    ap=prev+sparse@w.T
    projected=prev+((dv@V)@V.T)@w.T
    # Lower bound for ANY rank-r residual output, granting hindsight, real
    # coefficients and perfect knowledge of the actual BF16 target words.
    E=ref-prev
    L,U=torch.linalg.eigh(E@E.T)
    tail=L[:-r].clamp_min(0).sum().sqrt()
    oracle=prev+U[:,-r:]@(U[:,-r:].T@E)
    # Exact rounding to normal BF16 words requires |error| <= |target|/256.
    # The additive term also covers zero and subnormal words. This tests a
    # single final cast of a real rank-r correction to a BF16 anchor.
    cap=(ref.abs()/256+2.**-133).norm()
    rank_floor=int((L.clamp_min(0).cumsum(0)>cap.square()).sum().item())
    sv=torch.linalg.svdvals(A)
    return dict(n=len(ref),offline_ms=offline,condition=(sv[0]/sv[-1]).item(),
                inverse_norm=1./sv[-1].item(),r=r,
                ratio=tensor_ratio(tail,cap),tail_norm=float(tail),rounding_budget=float(cap),
                minimum_rank=rank_floor,operator_words=C.numel(),dense_words=w.numel(),replay_changed=drift,
                coordinate_reuse=(dv==0).double().mean().item(),calibration_energy=(s[:r].square().sum()/dt.square().sum()).item(),
                direct=error(prev,next_y,ref),pivoted=error(approx,next_y,ref),
                full_projection=error(projected,next_y,ref),top_changes=error(ap,next_y,ref),
                hindsight=error(oracle,next_y,ref))

def tensor_ratio(x,y):
    return (x/y.clamp_min(1.e-300)).item()

def evaluate(m,tok,job,out,step):
    data={}
    for split in ['train','validation']:
        points={i:[] for i in job['layers']}
        for c in [512,8192]:
            for j in range(3):
                src=load(job,f'kv_{split}_1_{c}_{j}.pt')
                for i in points:points[i].append(src[i]['ff'][0])
        data[split]={i:torch.cat(v) for i,v in points.items()}
        step()
    rows=[]
    for i in job['layers']:
        rec=run(m.model.layers[i].mlp,data['train'][i],data['validation'][i],job['rank'])
        rec.update(layer=i)
        print('DOWN',i,'rank floor',rec['minimum_rank'],'tail / cap',rec['ratio'],'relative medians',
              {k:rec[k]['relative']['median'] for k in ('direct','pivoted','top_changes','hindsight')})
        rows.append(rec);step()
    return dict(cases=rows,metrics=dict(min_bound=min(x['ratio'] for x in rows),
               min_rank=min(x['minimum_rank'] for x in rows),n_per_layer=rows[0]['n'],
               pivot_exact=sum(x['pivoted']['exact_rows'] for x in rows),
               avg_changed=100*sum(x['pivoted']['wrong_fraction'] for x in rows)/len(rows)),
               caveat='A fixed shared update subspace over three adjacent pass pairs. Bounds apply to real low-rank increments added to the previous rounded output followed by one BF16 cast, on replayed down-projection targets. No claim for adaptive or nonlinear decoders.')
