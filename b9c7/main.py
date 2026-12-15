from fast import *
@torch.inference_mode()
def run():
    m=load();d=data('train')
    torch.manual_seed(143)
    for b in (1,4):
        x=torch.randn(1024,b,2048,device='cuda',dtype=m.dtype)
        y=torch.stack([m.model.norm(v) for v in x])
        print('norm element differences',b,[(w,int((rms(x,m.model.norm.weight,w)!=y).sum())) for w in [512,128,32]])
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
