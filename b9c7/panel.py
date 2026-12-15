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
