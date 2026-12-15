from bench import *
from columns import *
@torch.inference_mode()
def run():
    report(phase='operands',of=2,step=0)
    m=load();d=data('validation')
    sample=down_rows(m)
    plans={}
    for i,r in enumerate([32,64]):
        plans[r]=tune(m,r,sample)
        report(step=i+1,of=2)
    del sample
    b,n=4,512
    report(phase='audit',step=0,of=2)
    for it,st in enumerate([138957,63096]):
        xx,starts=prompts(d,b,n,st);x=xx[:,:n].cuda()
        ref=native(m,x,keep=True)
        for name in ['control','reduce2','group2','tuned2','group4','tuned4']:
            if name in ['control','reduce2']:a=build(m,b,n,name)
            else:
                w=int(name[-1]);plan,idx=plans[w*16]
                if name.startswith('tuned') and idx is None:continue
                a=Grouped(m,b,n,w,True,plan,idx if name.startswith('tuned') else None)
                a.capture();sync()
            a(x)
            times=[timed(a,x) for _ in range(3)]
            audit=a.audit(*ref)
            forced=force_audit(a,x,ref)
            exchange=force_exchange(a,x,ref) if hasattr(a,'swaps') else None
            print(name,it,[round(q['ms'],3) for q in times],audit,forced['kv_bad'],None if exchange is None else exchange['kv_bad'])
            record('verify',b=b,n=n,mode=name,starts=starts,timing=times,audit=audit,forced=forced,exchange=exchange)
            del a
            gc.collect()
        del ref
        report(step=it+1,m={'request_ms':statistics.median(v['ms'] for v in times)})
run()
