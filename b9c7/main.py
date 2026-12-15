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
        for name in ['off','siblings','duplicate']:
            a=Fast(m,b,n) if name=='off' else Branch(m,b,n,share=name=='siblings')
            a.capture();sync()
            a(x)
            times=[timed(a,x) for _ in range(3)]
            audit=a.audit(*ref)
            forced=force_audit(a,x,ref)
            print(name,b,n,[(round(q['ms'],3),round(q['decode_ms'],4)) for q in times],audit,forced)
            record('verify',b=b,n=n,mode=name,starts=starts,timing=times,audit=audit,forced=forced)
            del a
            gc.collect()
        del ref
        report(step=it+1,m={'request_ms':statistics.median(v['ms'] for v in times)})
run()
