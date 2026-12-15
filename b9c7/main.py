from fast import *
@torch.inference_mode()
def run():
    m=load();d=data('train')
    report(phase='audit',step=0,of=3,unit='shapes')
    for i,(b,n) in enumerate(work):
        x=prompts(d,b,n,28610)[0][:,:n].cuda()
        ref=native(m,x,keep=True)
        a=Fast(m,b,n)
        for mode in ['separate','dense','sparse']:
            a.split=mode=='separate';a.sparse=mode!='dense'
            t=clock();a.capture();sync();setup=clock()-t
            a(x)
            times=[timed(a,x)['ms'] for _ in range(3)]
            z=a.audit(*ref)
            z.update(mode=mode,sp=a.sp,b=b,n=n,times=times,setup=setup)
            print(z);record('audit',**z)
        report(step=i+1,m={'request_ms':statistics.median(times)})
        del a,ref
run()
