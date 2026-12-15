from profiled import *
@torch.inference_mode()
def run():
    torch.manual_seed(301)
    m=load();d=data('validation')
    report(phase='audit',step=0,of=3)
    for i,(b,n) in enumerate(work):
        xx,s=prompts(d,b,n,159800+18317*i)
        x=xx[:,:n].cuda()
        ref=native(m,x,keep=True)
        try:native_profile(m,x)
        except Exception as e:print('profiler error',type(e).__name__,str(e)[:250])
        base_mem=torch.cuda.memory_allocated()
        for name in ['native','off','auto','separate','serial','pair','mean','anchor','last']:
            gc.collect();torch.cuda.empty_cache();sync()
            t=clock()
            a=build(m,b,n,name) if name!='native' else None
            fn=a or (lambda x:native(m,x))
            sync();setup=clock()-t
            fn(x)
            q=timed(fn,x);bad=int((torch.tensor(q['ids'])!=ref[0]).sum())
            print(b,n,name,round(q['ms'],3),'bad',bad,'ticks',a.ticks if a else None,'setup',round(setup,3))
            if a:
                q['pack_ms']=a.prepared.elapsed_time(pref);q['ticks']=a.ticks
                if isinstance(a,Diagonal):panel_audit(a,x)
                else:
                    q['normal']=a.audit(*ref)
                    if name!='serial':q['forced']=force_audit(a,x,ref)
                    print(name,q['normal'],q.get('forced'))
                if name=='off':
                    slots=activity(a,x)
                    q['slots']=slots.tolist()
            record('pilot',b=b,n=n,mode=name,starts=s,bad=bad,setup_s=setup,**q)
            del a,fn
        del ref
        gc.collect()
        omissions(m,slots,b,n)
        report(step=i+1,m={'request_ms':q['ms']})
run()
