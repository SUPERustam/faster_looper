"""Screening simulator. Actual waves can differ on temporarily wrong prefixes.
The decoder measurement, including work on off-trajectory states, is decisive.
"""
from front_plan import transition
import torch

def one(true,draft):
    t=0;dims=(0,);live=[None];waves=0;drafts=0;wide=0;uncertain=0
    while t<32:
        waves+=1
        exact=True;guesses=[];wide+=len(dims)
        emit=int(dims[0]==3)
        drafts+=1-emit
        for i,d in enumerate(dims):
            exact=exact and (i==0 or live[i]==true[t+i-1][3])
            if not exact:uncertain+=1
            g=(true if emit else draft)[t+i][d] if exact else -1-i
            guesses.append(g)
        k=next((j+1 for j in range(len(dims)-1) if guesses[j]!=live[j+1]),len(dims))
        assert not emit or not t or live[0]==true[t-1][3]
        live=live[emit:k];t,dims=transition(t,dims,k)
        if len(live)<len(dims):live.append(guesses[k-1])
    return [waves,drafts,wide,uncertain]

def four(true,draft):
    # Three choices at depth four. All rows must have an exact predecessor.
    waves=2;drafts=1;wide=2;use_draft=True
    for t in range(31):
        g=[row[t][1] for row in (draft if use_draft else true)]
        h=[row[t][2] for row in draft]
        z=[row[t][3] for row in true]
        revise=g!=h
        restart=any(a!=y and b!=y for a,b,y in zip(g,h,z))
        use_draft=restart or revise
        waves+=2+int(restart)+int(use_draft)
        drafts+=1+int(use_draft)
        wide+=4+int(restart)+int(use_draft)
    return [waves+2,drafts,wide+2,0]

def simulate(ref,draft,b):
    if b==1:
        return [one(x,y) for x,y in zip(ref,draft)]
    assert b==4
    return [four(ref[i:i+4],draft[i:i+4]) for i in range(0,len(ref),4)]

def check(v,q,b):
    ref=v['arg']
    a=ref.tolist()
    direct=simulate(a,a,b)
    actual=simulate(a,q.tolist(),b)
    delta=[u[0]-z[0] for u,z in zip(actual,direct)]
    return dict(raw=direct,selected=actual,waves_delta=delta,
        delta_per_group=sum(delta)/len(delta),drafts_per_group=sum(e[1] for e in actual)/len(actual),
        agreement=(q[:,:31,:3]==ref[:,:31,3:]).double().mean((0,1)).tolist(),
        raw_agreement=(ref[:,:31,:3]==ref[:,:31,3:]).double().mean((0,1)).tolist(),
        retained=(q[:,:31,:3]==ref[:,:31,:3]).double().mean((0,1)).tolist())
