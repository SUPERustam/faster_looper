from functools import lru_cache
import json
import os
from pathlib import Path
import torch

out = Path(os.environ['OUT'])
root = out.parent/'traces'


@lru_cache(None)
def successors(state):
    live = [i for i,p in enumerate(state) if p >= 0]
    assert live
    # Without an occupied next position, the scheduler cannot find a match.
    mandatory = max((i for i in live if state[i]+1 not in state), default=-1)
    picks = [i for i in live if i >= mandatory]
    if mandatory == -1:
        picks.append(-1)
    result = set()
    for pick in picks:
        child = state[pick]+1 if pick >= 0 and state[pick] < 30 else -1
        tail = tuple(state[i] if i >= pick else -1 for i in range(3))
        result.add((child,)+tail)
    return frozenset(result)


@lru_cache(None)
def plan(start, horizon, budget):
    frontier = {start}
    routes = []
    uncertain = 0
    for _ in range(horizon):
        verifier = {s[3]>=0 for s in frontier}
        uncertain += len(verifier)==2
        if uncertain > budget:
            break
        routes.append('D' if True in verifier else 'I')
        if any(s[3]==30 for s in frontier):
            break
        frontier = {t for s in frontier for t in successors(s)}
    assert routes
    return ''.join(routes)


def load(p):
    t=torch.load(p,mmap=True,weights_only=True,map_location='cpu')
    states=[tuple(row) for row in t['slots'].tolist()]
    assert states[0]==(0,-1,-1,-1)
    assert [s[3] for s in states if s[3]>=0]==list(range(31))
    assert all(b in successors(a) for a,b in zip(states,states[1:]))
    return states


def screen(states,horizon,budget):
    cursor=0
    patterns=[]
    safe_idle=0
    while cursor < len(states):
        pattern=plan(states[cursor],horizon,budget)
        assert cursor+len(pattern)<=len(states)
        for route,s in zip(pattern,states[cursor:cursor+len(pattern)]):
            assert route=='D' or s[3]<0
        patterns.append(pattern)
        safe_idle+=pattern.count('I')
        cursor+=len(pattern)
    return dict(reads=len(patterns),idle=len(states)-31,retained=safe_idle,
                patterns=sorted(set(patterns)),max_group=max(map(len,patterns)))


train=sorted(root.glob('train*.pt'))
valid=sorted(root.glob('validation*.pt'))
assert (len(train),len(valid))==(4,12)
bounds=(0,1,2,3,4)
calibration={k:[] for k in bounds}
with (out/'results.jsonl').open('x') as dest:
    for step,p in enumerate(train,1):
        states=load(p)
        for k in bounds:
            calibration[k].append(screen(states,8,k))
        print('::orx:: '+json.dumps(dict(phase='audit',step=step,of=16)))
    eligible=[k for k,rows in calibration.items()
              if 4*sum(r['retained'] for r in rows)>=3*sum(r['idle'] for r in rows)]
    chosen=min(eligible,key=lambda k:(sum(r['reads'] for r in calibration[k]),k))
    config=dict(chosen=chosen,training=calibration)
    print(json.dumps(config),file=dest,flush=True)
    print(json.dumps(config))
    for step,p in enumerate(valid,5):
        states=load(p)
        policies={'adaptive':(8,chosen),'fixed4':(4,4),'fixed8':(8,8),'unambiguous':(8,0)}
        row=dict(trace=p.stem,ticks=len(states),commit_reads=31,
                 policies={k:screen(states,*args) for k,args in policies.items()})
        print(json.dumps(row),file=dest,flush=True)
        print(json.dumps(row))
        print('::orx:: '+json.dumps(dict(phase='audit',step=step,of=16)))
