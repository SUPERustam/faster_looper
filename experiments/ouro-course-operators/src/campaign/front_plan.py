"""Finite masks for a four-pass autoregressive pipeline.

Depth d means d completed passes. Each live position in temporal order
is one weight RHS at the corresponding depth. A position may advance
only if its predecessor has already populated the same pass of the cache.
"""
def transition(t,dims,retain,n=32,width=4):
    # A position is committed only at depth four. Drop everything after
    # the earliest contradiction. The next fresh input is the readout of
    # the last retained position, in chronological order.
    emitted=int(dims[0]==3)
    t+=emitted
    new=tuple(d+1 for d in dims[emitted:retain])
    if t+len(new)<n and len(new)<width:
        new+=(0,)
    return t,new

def reachable(n=32,width=4):
    todo=[(0,(0,))]
    seen=set()
    while todo:
        t,dims=todo.pop()
        if (t,dims) in seen:continue
        seen.add((t,dims))
        assert t<=n and t+len(dims)<=n and bool(dims)==(t<n)
        assert tuple(sorted(set(dims),reverse=True))==dims
        assert all(0<=d<4 for d in dims) and len(dims)<=width
        for k in range(1,len(dims)+1):
            nxt=transition(t,dims,k,n,width)
            assert nxt[0]>t or nxt[1][0]>dims[0]
            todo.append(nxt)
    return seen

def address(dims,layout):
    """Pack 2-bit physical bank and relative-position fields per group."""
    physical=tuple(sorted(dims,key=layout.__getitem__))
    banks=tuple(layout[d] for d in physical)
    bank_bits=sum(bank<<(2*i) for i,bank in enumerate(banks))
    pos_bits=sum(dims.index(d)<<(2*i) for i,d in enumerate(physical))
    return physical,banks,bank_bits,pos_bits

def parts(banks,joint):
    """Group only arithmetic progressions of KV banks in a single view."""
    if not joint:return [(i,i+1,1) for i in range(len(banks))]
    out=[]
    i=0
    while i<len(banks):
        step=banks[i+1]-banks[i] if i+1<len(banks) else 1
        j=i+1
        while j<len(banks) and j-i<2 and banks[j]-banks[j-1]==step:
            j+=1
        out.append((i,j,step))
        i=j
    return out

def audit():
    from itertools import permutations
    visits=0
    for width in range(1,5):
        live=reachable(32,width)
        for t,dims in live:
            if not dims:continue
            for layout in permutations(range(4)):
                physical,banks,bank_bits,pos_bits=address(dims,layout)
                for i,d in enumerate(physical):
                    assert ((bank_bits>>(2*i))&3)==layout[d]
                    assert ((pos_bits>>(2*i))&3)==dims.index(d)
                for joint in (False,True):
                    groups=parts(banks,joint)
                    assert all(stop-first<=2 for first,stop,_ in groups)
                    assert [x for i,j,z in groups for x in range(banks[i],banks[j-1]+1,z)]==list(banks)
                visits+=1
        # Track the farthest materialized column in each pass bank.
        # Enumerate every mismatch branch, not just typical trajectories.
        todo=[(0,(0,),(-1,)*4)]
        seen=set()
        max_backstep=0
        while todo:
            t,dims,high=todo.pop()
            if (t,dims,high) in seen:continue
            seen.add((t,dims,high))
            h=list(high)
            for i,d in enumerate(dims):
                p=t+i
                assert h[d]>=p-1
                max_backstep=max(max_backstep,h[d]-p)
                h[d]=p
            for k in range(1,len(dims)+1):
                todo.append((*transition(t,dims,k,32,width),tuple(h)))
            if t==32:assert h==[31]*4
        assert max_backstep<=max(0,width-2)
        print('width',width,'schedules',len(live),'live masks',len({d for _,d in live if d}),
              'cache states',len(seen),'farthest stale offset',max_backstep)
    print('address tests',visits)
if __name__=='__main__':audit()
