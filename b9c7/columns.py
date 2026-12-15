from ordered import *
import hashlib
clib=ctypes.CDLL('/tmp/b9c7/'+out.name+'_lt.so')
clib.apply.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*5
clib.attributes.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
class Lt:
    def __init__(self,r):
        self.r=r;self.n=clib.configure(r);assert self.n>=0,self.n
        self.buf=torch.empty(32*1024*1024,device='cuda',dtype=torch.uint8)
    def attrs(self,i):
        p=(ctypes.c_int*10)()
        assert clib.attributes(self.r,i,p)==0
        return dict(zip(['from','id','tile','split','scheme','swizzle','option','stages','shape','cluster'],list(p)))
    def __call__(self,x,w,i):
        assert x.numel()==self.r*5632 and x.is_contiguous() and w.is_contiguous() and x.dtype==w.dtype==torch.bfloat16
        y=x.new_empty((*x.shape[:-1],2048))
        err=clib.apply(self.r,i,x.data_ptr(),w.data_ptr(),y.data_ptr(),self.buf.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if err:raise ValueError((i,err))
        return y
def down_rows(m):
    # All 24 layers, real generated decode inputs, original batch four.
    x=prompts(data('train'),4,512,57339)[0][:,:512].cuda()
    z=fwd(m,x);rows=[[] for _ in range(24)]
    hooks=[l.mlp.down_proj.register_forward_pre_hook(lambda module,a,j=j:rows[j].append(a[0].view(4,5632))) for j,l in enumerate(m.model.layers)]
    for _ in range(4):
        z=fwd(m,z.logits[:,-1].argmax(-1,keepdim=True),z.past_key_values)
    for h in hooks:h.remove()
    return [(torch.cat(xs),l.mlp.down_proj.weight) for xs,l in zip(rows,m.model.layers)]
def cancel(r):
    # One row per triplet. Keep terms separated in the K direction so
    # a single MMA cannot absorb both large terms with the witness.
    rand=random.Random(30184)
    t=[]
    for i in range(2048):
        if i<1080:
            s=i//360
            j=i%360
            a,b,c=sorted([0,24+j*15,5631])
            t.append([(a,b,c),(a,c,b),(b,c,a)][s])
        else:t.append(tuple(32*v for v in rand.sample(range(176),3)))
    w=torch.zeros((2048,5632),dtype=torch.bfloat16,device='cuda')
    ix=torch.tensor(t,device='cuda')
    for j,k in enumerate([2.**30,-2.**30,1.]):w[torch.arange(2048),ix[:,j]]=k
    x=torch.ones((r,5632),dtype=torch.bfloat16,device='cuda')
    return x,w
def checked(x,w):
    return torch.cat([F.linear(v,w) for v in x.split(4)])
def micro(fn,inputs):
    # Replay 24 different down matrices. A single resident matrix would
    # measure cache reuse that does not occur inside a recurrent tick.
    def sweep():
        for x,w in inputs:fn(x,w)
    sweep()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):sweep()
    for _ in range(3):g.replay()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    t=[]
    for j in range(7):
        a.record()
        for _ in range(5):g.replay()
        b.record();b.synchronize();t.append(1000*a.elapsed_time(b)/5/len(inputs))
    return t
def tune(m,r,source):
    sync();start=clock()
    lt=Lt(r);c,w=cancel(r)
    ref=checked(c,w)
    def diff(a,b):return int((a.view(torch.int16)!=b.view(torch.int16)).sum())
    fingerprint=hashlib.sha256(ref[0].float().cpu().numpy().tobytes()).hexdigest()
    print('probe',r,lt.n,clib.ltversion(),fingerprint,diff(F.linear(c,w),ref))
    pairs=[(x[:r],p) for x,p in source]
    refrows=[checked(x,p) for x,p in pairs]
    scores={};nprobe=0;nf=0
    for i in range(lt.n):
        spec=dict(rows=r,idx=i,**lt.attrs(i))
        try:y=lt(c,w,i)
        except ValueError as ex:
            record('plans',**spec,skipped=str(ex));continue
        miss=diff(y,ref)
        if miss:
            record('plans',**spec,probe=miss);continue
        nprobe+=1
        z=torch.stack([(lt(v,t,i).view(torch.int16)!=target.view(torch.int16)).sum() for (v,t),target in zip(pairs,refrows)])
        bad=int(z.sum())
        if bad:
            record('plans',**spec,probe=0,different=bad);continue
        nf+=1
        times=micro(lambda x,w:lt(x,w,i),pairs)
        scores[i]=statistics.median(times)
        record('plans',**spec,probe=0,different=0,us=times)
    t0=micro(lambda x,w:torch.cat([F.linear(y,w) for y in x.split(16)]),pairs)
    t1=micro(F.linear,pairs)
    pick=min(scores,key=scores.get) if scores else None
    sync();summary=dict(rows=r,version=clib.ltversion(),candidates=lt.n,probe_ok=nprobe,real_ok=nf,hash=fingerprint,split_us=t0,dense_us=t1,winner=pick,us=scores.get(pick),spec=None if pick is None else lt.attrs(pick),cold_tuning_s=clock()-start)
    record('winner',**summary)
    print('exact',r,nprobe,nf,'split',round(statistics.median(t0),4),'wide',round(statistics.median(t1),4),'tuned',scores.get(pick),summary['spec'],'seconds',round(summary['cold_tuning_s'],3))
    return lt,pick
class Grouped(Ordered):
    def __init__(self,m,b,n,w,share=True,plan=None,idx=None):
        super().__init__(m,b,n,w,share,True)
        self.plan=plan;self.idx=idx
    def linear(self,x,w):
        if w.size(1)!=5632:return F.linear(x,w)
        if self.idx is not None:return self.plan(x,w,self.idx)
        return super().linear(x,w)

