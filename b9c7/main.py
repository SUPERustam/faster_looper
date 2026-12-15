from wave import *
@torch.inference_mode()
def run():
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    print('native and wave efficient only')
    m=load();d=data('train')
    report(phase='audit',step=0,of=3,unit='shapes')
    for i,(b,n) in enumerate(work):
        x=prompts(d,b,n,28610)[0][:,:n].cuda()
        t=clock()
        a=Wave(m,b,n);a.capture();sync()
        print('capture',b,n,clock()-t)
        ref=native(m,x,keep=True)
        ref2=native(m,x,keep=True)
        print('native self',b,n,(torch.stack(ref[2])!=torch.stack(ref2[2])).sum().item())
        del ref2
        for force in [False,True]:
            q=timed(lambda x:a(x,force),x)
            z=a.audit(*ref)
            z.update(b=b,n=n,forced=force,ms=q['ms'],prefill=q['pref_ms'],decode=q['decode_ms'])
            print(z);record('audit',**z)
        report(step=i+1,m={'request_ms':q['ms']})
        del a,ref
run()
