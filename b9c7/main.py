from bench import *
@torch.inference_mode()
def run():
    report(phase='audit',step=0,of=3)
    m=load();d=data('validation')
    for it,(b,n,st) in enumerate([(1,8192,15133),(1,512,35979),(4,512,138957)]):
        xx,starts=prompts(d,b,n,st)
        x=xx[:,:n].cuda();y=xx[:,n:].cuda()
        ref=native(m,x,keep=True)
        for name in ['solo','control','layout2','reduce2','repeat2']+(['reduce4','repeat4'] if b==1 else []):
            a=build(m,b,n,name)
            a(x)
            times=[timed(a,x) for _ in range(3)]
            audit=a.audit(*ref)
            forced=force_audit(a,x,ref)
            exchange=force_exchange(a,x,ref) if hasattr(a,'swaps') else None
            print(name,b,n,[(round(q['ms'],3),round(q['decode_ms'],4)) for q in times],audit,forced['kv_bad'],None if exchange is None else exchange['kv_bad'])
            record('verify',b=b,n=n,mode=name,starts=starts,timing=times,audit=audit,forced=forced,exchange=exchange)
            del a
            gc.collect()
        del ref
        report(step=it+1,m={'request_ms':statistics.median(v['ms'] for v in times)})
run()
