from codec import *
def teacher(m,x,labels):
    logits=[];c=None
    for i in range(32):
        z=fwd(m,x,c);c=z.past_key_values
        x=labels[:,i:i+1]
        logits.append(z.logits[:,-1])
    return torch.stack(logits,1)
def score(y,ref,label):
    target=label.flatten()
    x=y.reshape(-1,49152).float()
    a=ref.reshape_as(x).float()
    return dict(nll=F.cross_entropy(x,target,reduction='none').tolist(),correct=(x.argmax(1)==target).int().tolist(),agree=(x.argmax(1)==a.argmax(1)).int().tolist(),diff=int((x!=a).sum()),err=float((x-a).abs().max()),kl=float(F.kl_div(x.log_softmax(1),a.softmax(1),reduction='batchmean')))
def candidate(m,b,n,mode):
    if mode in ('off','auto','separate','dense'):
        a=Fast(m,b,n,split=mode=='separate')
        if mode=='auto':a.sp=0
        if mode=='dense':a.sparse=False
    else:a=Panel(m,b,n,mode)
    a.capture();sync()
    return a
def assess(a,x,y):
    a.teach[:,:32].copy_(y)
    _,_,z=a(x)
    a.teach.fill_(-1)
    return z.clone()
