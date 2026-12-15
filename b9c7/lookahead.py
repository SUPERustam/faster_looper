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
