"""What fraction of shared read traffic is really eligible for certification?"""
import torch
from certificates import fit,bound
from tracebank import now,bank,flat,qstats
from front_plan import reachable

def profile(h,fac,W,z=64):
    mu,P,T,e,shift,_=fac
    prev=h[:,0]@W.T
    chosen=prev.argmax(-1)
    target=(h[:,1]*W[chosen]).sum(-1)
    d=h[:,1]-h[:,0]
    pc=d-mu
    proj=pc@P
    res=(pc-proj@P.T).norm(dim=1)
    raw=prev+d.norm(dim=1)[:,None]*W.norm(dim=1)
    subspace=prev+shift+proj@T.T+res[:,None]*e
    return dict(raw=raw,subspace=subspace,target=target,prev=prev,proj=proj,res=res,stepnorm=d.norm(dim=1))

def group(a,order,width):
    return a.index_select(-1,order).unflatten(-1,(-1,width))

def evaluate(m,tok,job,out,step):
    # All useful speculative frontiers in B1 need either the full final head
    # or the first depth (no previous score). A depth without successors
    # at the very last position does not need a proposed input at all.
    states=sorted(reachable(32))
    useful=[(t,d) for t,d in states if d and d[0]<3 and t+len(d)<32]
    no_first=[(t,d) for t,d in useful if 0 not in d]
    # At t+len(d)==32 a final depth-1 RHS would predict no successor.
    # Retain this edge case as a possible source of tiny additional savings.
    near_end=[(t,d) for t,d in states if d and d[0]<3 and t+len(d)==32 and len(d)>1]
    train=flat(bank(job,'train'),'hidden')[:,1:3].double()
    val=bank(job,'validation')[(4,512)]
    W=m.lm_head.weight.double()
    rank=job['rank'];width=job['group']
    start=now()
    fac=fit(train[:,1]-train[:,0],W,rank,True)
    mu,P,T,e,shift,_=fac
    tight=[];simple=[]
    for h in train.split(96):
        outp=profile(h,fac,W)
        tight.append((outp['subspace']<outp['target'][:,None]).sum(0))
        simple.append((outp['raw']<outp['target'][:,None]).sum(0))
    orders=dict(contiguous=torch.arange(len(W),device=W.device),norm=W.norm(dim=1).argsort(),
                tail=e.argsort(),projected_frequency=sum(tight).argsort(stable=True),
                raw_frequency=sum(simple).argsort(stable=True))
    setup=now()-start
    step()
    # Restoring runs a shared h3 readout on every batch member except
    # at the last output position. These rows have already reached h2.
    H=val['hidden'][:,:31,1:3].reshape(-1,4,31,2,2048).transpose(1,2).reshape(-1,2,2048).double()
    rows=[]
    for name,o in orders.items():
        pooled={key:[] for key in ('raw','subspace','clustered','ball','hindsight')}
        Tgroup=T[o].view(-1,width,rank)
        cent=Tgroup.mean(1)
        radius=(Tgroup-cent[:,None]).norm(dim=2).amax(1)
        boundfail=0;matches=0
        for h in H.split(64):
            p=profile(h,fac,W)
            prevmax=group(p['prev'],o,width).amax(-1)
            blocked=prevmax+group(shift,o,width).amax(-1)+p['proj']@cent.T
            blocked+=p['proj'].norm(dim=1)[:,None]*radius+p['res'][:,None]*group(e,o,width).amax(-1)
            ball=prevmax+p['stepnorm'][:,None]*group(W.norm(dim=1),o,width).amax(-1)
            exact=h[:,1]@W.T
            oracle=group(exact,o,width).amax(-1)
            fresh=exact.amax(-1)
            matches+=int((p['target']>=fresh-1.e-8).sum())
            for key,ub in [('subspace',group(p['subspace'],o,width).amax(-1)),
                           ('raw',group(p['raw'],o,width).amax(-1)),('clustered',blocked),
                           ('ball',ball),('hindsight',oracle)]:
                boundfail+=int((ub+1.e-8<oracle).sum())
                # Unions of work: the block must be ruled out for all four.
                mask=(ub+1.e-8<p['target'][:,None]).view(-1,4,len(W)//width)
                pooled[key].append(mask.all(1).double().mean(1))
        cost=dict(raw=5/2048,subspace=(4+2+rank)/2048+rank/len(W),
                  clustered=4/2048+(rank+3)/(width*2048)+rank/len(W),ball=4/2048+1/(width*2048),hindsight=0.)
        rec=dict(name=name,witness_hits=matches,n=len(H),real_violations=boundfail)
        for k,arrays in pooled.items():
            fraction=torch.cat(arrays)
            rec[k]=dict(skip=qstats(fraction),net=100*(fraction.mean().item()-cost[k]))
        rows.append(rec)
        print('GROUP',name,'net estimates',{k:round(rec[k]['net'],4) for k in pooled},'violations',boundfail)
        step()
    return dict(cases=rows,setup_ms=setup,b1_states=len(useful),b1_eligible=no_first,b1_tail=near_end,
        metrics=dict(best_subspace=max(x['subspace']['net'] for x in rows),best_coarse=max(x['clustered']['net'] for x in rows),
                     best_raw=max(x[k]['net'] for x in rows for k in ('raw','ball')),
                     first_free=len(no_first),violations=sum(x['real_violations'] for x in rows)),
        caveat='A real-arithmetic previous-argmax witness and idealized BF16 word traffic. No rounding guarantee. Minor witness reads, synchronizations, launch, packing, validation and retained score writes are omitted. Physical row permutations are granted for free. Prefix-end and mixed-shortlist variants are not credited.')
