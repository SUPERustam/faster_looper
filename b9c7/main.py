from wave import *
@torch.inference_mode()
def run():
    m=load();d=data('train')
    report(phase='audit',step=0,of=3,unit='shapes')
    for i,(b,n) in enumerate(work):
        x=prompts(d,b,n,28610)[0][:,:n].cuda()
        t=clock()
        a=Wave(m,b,n);a.capture();sync()
        print('capture',b,n,clock()-t)
        ref=native(m,x,keep=True)
        for mode in ['aligned','forced','auto']:
            if mode=='auto':a.sp=0;a.capture()
            force=mode=='forced'
            q=timed(lambda x:a(x,force),x)
            z=a.audit(*ref)
            z.update(mode=mode,sp=a.sp,b=b,n=n,forced=force,ms=q['ms'],prefill=q['pref_ms'],decode=q['decode_ms'])
            print(z);record('audit',**z)
        report(step=i+1,m={'request_ms':q['ms']})
        del a,ref
run()
