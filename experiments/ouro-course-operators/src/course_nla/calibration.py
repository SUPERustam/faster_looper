"""Teacher-forced training-split inputs for closed-form operator calibration."""
import torch
from panels import select
from ledger import write
from tracebank import now,bank,flat,ROOT,load

def positions(m,tok,job,out,step):
    start=now()
    panels,manifest=select(tok,'train',[[8,512,job['chunks']]],job['seed']+901)
    write(out/'calibration.json',manifest)
    chunks=[]
    for i,chunk in enumerate(panels[8,512]):
        x=chunk[:,:512].contiguous().cuda()
        _,h,_=m.model(input_ids=x,use_cache=False)
        assert len(h)==4 and h[0].shape==(8,512,2048)
        chunks.append(torch.stack(h,2).flatten(0,1))
        if (i+1)%4==0:step()
    prefill=torch.cat(chunks)
    generated=flat(bank(job,'train'),'hidden')
    rows=torch.cat((prefill,generated))
    info=dict(prefill=len(prefill),generated=len(generated),ms=now()-start)
    print('CALIBRATION',info)
    return rows,info
