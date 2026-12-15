from codec import *
@torch.inference_mode()
def run():
    m=load();d=data('validation')
    report(phase='audit',step=0,of=3,unit='shapes')
    for i,(b,n) in enumerate([work[1],work[0],work[2]]):
        xx=[prompts(d,b,n,201000+j*11500)[0][:,:n].cuda() for j in range(3)]
        paths={}
        for name in ['off','rank','mean']:
            start=clock()
            a=Fast(m,b,n) if name=='off' else Panel(m,b,n,name)
            a.capture();sync()
            setup=clock()-start
            a(xx[0])
            print('setup',b,n,name,setup,'used',a.used)
            paths[name]=a
        ref=[native(m,x,keep=True) for x in xx]
        for j,x in enumerate(xx):
            for name in ['native','off','rank','mean']:
                a=paths.get(name)
                func=a if a else lambda x:native(m,x)
                q=timed(func,x)
                q.update(mode=name,b=b,n=n,sample=j)
                if a:
                    q.update(ticks=a.ticks,pack_ms=a.prepared.elapsed_time(pref))
                q.update(bad=int((torch.tensor(q['ids'])!=ref[j][0]).sum()))
                print('live',{k:round(v,3) if isinstance(v,float) else v for k,v in q.items() if k not in ['ids','peak_GB']})
                record('pilot',**q)
                if name=='off':print('audit',a.audit(*ref[j]))
        report(step=i+1,m={'request_ms':q['ms']})
        del a,paths,ref,func
run()
