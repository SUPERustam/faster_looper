from factor import *
worker=int(sys.argv[1])
sl=slice(worker*12,(worker+1)*12)
def read(label):
    v=torch.load(base/'traces'/(label+'.pt'),mmap=True,weights_only=True)
    return {k:v[k][sl].cuda().float() for k in ['q','y','k','v']}|dict(slots=v['slots'],n=v['prompt'].size(1))
def metrics(t,k,v):
    q=t['q'];y=t['y'];n=t['n']
    mk=torch.arange(n+31,device='cuda')[None,:]<=torch.arange(n,n+31,device='cuda')[:,None]
    p=(q@k.mT/128**.5).masked_fill(~mk,-torch.inf).softmax(-1)
    pred=p@v
    err=(pred-y).square().sum((-1,-2))
    den=y.square().sum((-1,-2))
    return err,den
@torch.inference_mode()
def run():
    t0=clock()
    tr=[read('train'+str(j)+'_0') for j in range(4)]
    slots=torch.cat([t['slots'] for t in tr])
    sync();start=clock()
    fs=[fit(torch.cat([t[name][:,:,8:-87] for t in tr],2)) for name in ['k','v']]
    sync();print(worker,'load+fit',start-t0,clock()-start)
    torch.save(fs,out/f'factors{worker}.pt')
    del tr
    for n in [8192,512]:
        T=n-64
        conf=list(configs(slots,T))
        params=[(args,[factor(f,*args[:3]) for f in fs]) for args in conf]
        print(worker,'factors',n,len(params))
        for j in range(4):
            for ix in ([0] if n==8192 else [1,2]):
                label=f'validation{j}_{ix}';t=read(label)
                e,d=metrics(t,t['k'],t['v'])
                rows=[]
                def save(mode,s,p,r,e):
                    row=dict(label=label,n=n,mode=mode,s=s,p=p,r=r,**prices(t['slots'],T,mode,s,p,r))
                    row.update(err=float(e.sum()),den=float(d.sum()),rel=float((e.sum()/d.sum()).sqrt()),per_pass=(e.sum(0)/d.sum(0)).sqrt().tolist())
                    rows.append(row)
                    record('errors'+str(worker),**row)
                save('ind',0,128,128,e)
                # Full reference plus BF16 differences, no basis or compression
                def delta(x):return x[:,3:]+bf(x-x[:,3:])
                e0,_=metrics(t,delta(t['k']),delta(t['v']))
                record('raw'+str(worker),label=label,err=float(e0.sum()),den=float(d.sum()),fp32=float(e.sum()))
                for (mode,s,p,r),ab in params:
                    def approx(name,f,fac):
                        x=t[name]
                        z=decode(x[:,:,8:-87],f,mode,s,p,r,fac)
                        return torch.cat([x[:,:,:8],z,x[:,:,-87:]],2)
                    k,v=[approx(name,f,fac) for name,f,fac in zip(['k','v'],fs,ab)]
                    a,_=metrics(t,k,v)
                    save(mode,s,p,r,a)
                print(worker,label,'rank64',[(x['mode'],x['s'],x['p'],round(x['bytes']/x['full'],3),round(x['rel'],4)) for x in rows if x['r']==64])
                if not worker:report(step=(j+1 if n==8192 else 4+2*j+ix),m={'relative_error':rows[-1]['rel']})
run()
