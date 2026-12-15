import os
import json
from pathlib import Path
import torch

out = Path(os.environ["OUT"])
traces = out.parent / "traces"
shifts = torch.arange(16, device="cuda")


def audit(raw, counts, tail):
    # One row is one independently addressed tile with four 128-word passes.
    n = len(raw)
    planes = ((raw.long().unsqueeze(2) >> shifts[None,None,:,None]) & 1).bool()
    zeros = ~planes.any(-1)
    ones = planes.all(-1)
    variable = ~(zeros | ones)
    results = {'raw': tail + sum(m.bit_count()*c for m,c in enumerate(counts))*256*n}
    for mode in ('private','shared'):
        # Descriptor values: 0 zero, 1 one, 2 literal, 3..5 prior pass.
        desc = torch.where(zeros, 0, torch.where(ones, 1, 2))
        if mode == 'shared':
            for j in range(1,4):
                for i in reversed(range(j)):
                    equal = (planes[:,i] == planes[:,j]).all(-1)
                    desc[:,j] = torch.where(equal & variable[:,j], 3+i, desc[:,j])
        own = desc == 2
        addresses = (own.flatten(1).long().cumsum(1)-1).reshape_as(desc)
        # Pack 128-bit planes consecutively into the tile's literal pool.
        # Resolve references; descriptor selection points to first equal pass.
        for j in range(1,4):
            for i in range(j):
                addresses[:,j] = torch.where(desc[:,j]==3+i, addresses[:,i], addresses[:,j])
        restored = torch.empty_like(planes)
        literals = planes[own]
        starts = own.sum((1,2)).cumsum(0)-own.sum((1,2))
        restored[variable] = literals[(starts[:,None,None]+addresses)[variable]]
        restored[~variable] = ones[~variable].unsqueeze(-1).expand(-1,128)
        words = (restored.long() << shifts[None,None,:,None]).sum(2).short()
        assert torch.equal(words,raw)
        # Every tile's header and literal pool start on sector boundaries.
        # Count distinct 32-byte sectors fetched once per tile and tick.
        total = tail
        for m,c in enumerate(counts):
            if not m or not c:
                continue
            active = [i for i in range(4) if (1 << i) & m]
            indices = (addresses[:,active]//2).clamp_min(0).flatten(1)
            sectors = torch.zeros(n,32,device='cuda',dtype=torch.int32)
            sectors.scatter_add_(1,indices,variable[:,active].int().flatten(1))
            total += int(c * 32 * (n + (sectors>0).sum().item()))
        results[mode] = total
    return results


def main():
    paths = [p for split in ('train','validation') for p in sorted(traces.glob(split+'*.pt'))]
    assert len(paths) == 16 and torch.cuda.device_count() == 1
    with (out/'results.jsonl').open('x') as f:
        for step,p in enumerate(paths,1):
            t = torch.load(p,mmap=True,weights_only=True)
            n = t['prompt'].size(1)
            live = t['slots'] >= 0
            counts = torch.bincount((live * torch.tensor([1,2,4,8])).sum(1),minlength=16).tolist()
            tail = 256*int((t['slots'][live]+1).sum())
            total = dict(raw=0,private=0,shared=0)
            for axis in ('k','v'):
                for h in (0,16,32,46):
                    words = t[axis][h,:,:n].transpose(0,1).contiguous().view(torch.int16).cuda()
                    result = audit(words,counts,tail)
                    print(json.dumps(dict(trace=p.stem,head=h,axis=axis,**result)),file=f)
                    for key in total:
                        total[key] += result[key]
            f.flush()
            print(p.stem,total)
            print('::orx:: '+json.dumps(dict(phase='audit',step=step,of=16)))
main()
