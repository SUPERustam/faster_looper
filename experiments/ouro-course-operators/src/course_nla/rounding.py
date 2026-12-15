"""Weight-only INT8 drafts. All recurrent states and emitting heads stay BF16."""
import torch, triton
import triton.language as tl
from tracebank import now,ROOT,bank,flat,qstats
from ledger import read,write
from policy import check

def triangular(h,wt,eps):
    H=h.double()
    a=wt.double()
    gram=(H.T@(H*a[:,None]))/a.sum()
    gram.diagonal().add_(eps*gram.diagonal().mean())
    # H=U D U^T with U unit upper, for left-to-right error feedback.
    L=torch.linalg.cholesky(gram.flip((0,1))).flip((0,1))
    U=L/L.diagonal()[None,:]
    defect=(L@L.T-gram).norm()/gram.norm()
    assert defect<1.e-10
    return U.float(),dict(defect=float(defect),diag_min=float(L.diagonal().min()),diag_max=float(L.diagonal().max()))

def encode(W,U=None,bits=8,tile=32):
    limit=2**(bits-1)-1
    scale=W.float().abs().amax(1).clamp_min(1.e-16)/limit
    X=(W.float().T.contiguous()/scale)
    if U is None:
        Q=X.round().clamp(-limit,limit).to(torch.int8)
    else:
        # Preserve the unmodified matrix for each block's feedback row.
        # err[j] = X[j] - Q[j], not the error of the shifted value.
        extra=torch.zeros_like(X)
        Q=torch.empty_like(X,dtype=torch.int8)
        for k in range(0,len(X),tile):
            end=min(k+tile,len(X))
            for j in range(k,end):
                q=(X[j]+extra[j]).round().clamp(-limit,limit)
                Q[j]=q
                if j+1<end:
                    extra[j+1:end].addcmul_(U[j,j+1:end,None],(X[j]-q)[None,:])
            if end<len(X):
                extra[end:].addmm_(U[k:end,end:].T,X[k:end]-Q[k:end].float())
    return Q.T.contiguous(),scale

@triton.jit
def _readout(X,Q,S,Y,B:tl.constexpr,N:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    rows=tl.arange(0,16)
    cols=tl.program_id(0)*BN+tl.arange(0,BN)
    idx=tl.arange(0,BK)
    acc=tl.full((16,BN),0.,tl.float32)
    for k in range(0,2048,BK):
        x=tl.load(X+rows[:,None]*2048+k+idx[None,:],rows[:,None]<B,0.)
        wt=tl.load(Q+cols[:,None]*2048+k+idx[None,:])
        acc=tl.dot(x,tl.trans(wt.to(tl.bfloat16)),acc)
    scale=tl.load(S+cols)
    tl.store(Y+rows[:,None]*N+cols[None,:],acc*scale[None,:],rows[:,None]<B)

def int8(x,W,s,layout):
    n=len(W)
    b=x.numel()//2048
    bn,bk,warps,stages=layout
    assert b<=16 and x.is_contiguous() and n%bn==0
    y=torch.empty((*x.shape[:-1],n),dtype=torch.bfloat16,device=x.device)
    _readout[(n//bn,)](x,W,s,y,b,n,bn,bk,num_warps=warps,num_stages=stages)
    return y

def micro(fn,reps=100):
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):fn()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):z=fn()
        samples=[]
        for _ in range(5):
            events=[torch.cuda.Event(enable_timing=True) for i in range(2)]
            events[0].record()
            for __ in range(reps):graph.replay()
            events[1].record();events[1].synchronize()
            samples.append(1000*events[0].elapsed_time(events[1])/reps)
    torch.cuda.current_stream().wait_stream(stream)
    return dict(median_us=sorted(samples)[2],samples_us=samples)

def evaluate(m,tok,job,out,step):
    W=m.lm_head.weight
    tr=bank(job,'train')
    val=bank(job,'validation')
    H=flat(tr,'hidden')[:,:3].reshape(-1,2048)
    z=flat(tr,'arg')
    ok=(z[:,:3]==z[:,3:]).reshape(-1).float()
    s=flat(tr,'top')[:,:3].reshape(-1,2).float()
    gap=(s[:,0]-s[:,1]).clamp_min(0)
    # Give extra weight to a small-margin already-correct draft. All fitting uses
    # only calibration rows and original predictions.
    benefit=(1+3*ok/(1+gap))*torch.tensor([1.,2.,3.],device=H.device).repeat(len(z))
    weights=dict(nearest=None,all=torch.ones_like(benefit),margin=benefit)
    step()
    rows=[];stats={};layouts=[]
    for key,v in weights.items():
        t=now()
        U,diag=triangular(H,v,job['damping']) if v is not None else (None,{})
        q,sc=encode(W,U)
        diag['encode_ms']=now()-t
        diag['packed_bytes']=q.numel()+4*len(sc)
        stats[key]=diag
        print('QUANT',key,diag)
        torch.save((q.cpu(),sc.cpu()),out/(key+'.pt'))
        step()
        # Check the INT8 integer entries times BF16 inputs, then scale only
        # after accumulation, matching the planned draft kernel.
        for (b,c),data in val.items():
            raw=data['hidden'][:,:,:3].reshape(-1,2048)
            guesses=[];relative=[];winner=[]
            for x in raw.split(256):
                approx=((x.float()@q.float().T)*sc).bfloat16()
                exact=m.lm_head(x)
                a=approx.argmax(1); guesses.append(a)
                winner.append((exact.argmax(1)==a).float())
                relative.append((approx.float()-exact.float()).norm(dim=1)/exact.float().norm(dim=1))
            pred=torch.cat(guesses).reshape(len(data['hidden']),32,3)
            rec=check(data,pred,b)
            rec.update(b=b,c=c,method=key,rel=qstats(torch.cat(relative)),preserved=float(torch.cat(winner).mean()))
            rows.append(rec)
            print('ORDER',key,b,c,'extra',sum(rec['waves_delta']),'unchanged',rec['preserved'])
        step()
    # The same control/variant kernel. Its timing is only a component screen.
    for count in (1,2,3,4):
        x=H[:count].reshape(count,1,-1).contiguous()
        target=((x.float()@q.float().T)*sc).bfloat16()
        base=micro(lambda: m.lm_head(x).argmax(-1))
        times=[]
        for layout in job['layouts']:
            actual=int8(x,q,sc,layout)
            maxerr=float((actual-target).abs().max())
            winnerchange=int((actual.argmax(-1)!=target.argmax(-1)).sum())
            res=micro(lambda: int8(x,q,sc,layout).argmax(-1))
            times.append(dict(layout=layout,max_abs=maxerr,ids=winnerchange,**res))
        best=min(times,key=lambda a:a['median_us'])
        print('KERNEL',count,base['median_us'],best['median_us'],best['layout'])
        layouts.append(dict(n=count,base=base,times=times,best=best))
        step()
    metrics={k+'_extra':sum(sum(r['waves_delta']) for r in rows if r['method']==k) for k in weights}
    metrics['avg_us_saved']=sum(r['base']['median_us']-r['best']['median_us'] for r in layouts)/len(layouts)
    return dict(cases=rows,setup=stats,components=layouts,metrics=metrics,
       caveat='Simulated extra sweeps and microseconds per draft head. Concurrent component signal only. Matrix factors are fitted on train. No quantization of any verified position or emission wave. No latency claim.')
