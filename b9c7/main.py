from paths import *
from branch import Branch
import gc
@torch.inference_mode()
def run():
    report(phase='audit',step=0,of=3)
    m=load();d=data('validation')
    for it,(b,n) in enumerate([work[1],work[0],work[2]]):
        xx,starts=prompts(d,b,n,210072+it*7395)
        x=xx[:,:n].cuda();y=xx[:,n:].cuda()
        ref=native(m,x,keep=True)
        for name in ['solo','siblings','duplicate']+(['wide','wide_dup'] if b==4 else []):
            a=build(m,b,n,name)

            a(x)
            times=[timed(a,x) for _ in range(3)]
            audit=a.audit(*ref)
            forced=force_audit(a,x,ref)
            exchange=force_exchange(a,x,ref) if hasattr(a,'swaps') else None
            print(name,b,n,"backup",exchange,"times",[(round(q['ms'],3),round(q['decode_ms'],4)) for q in times],audit,forced)
            record('verify',b=b,n=n,mode=name,starts=starts,timing=times,audit=audit,forced=forced,exchange=exchange)
            del a
            gc.collect()
        del ref
        report(step=it+1,m={'request_ms':statistics.median(v['ms'] for v in times)})
run()
