from paths import *
import gc,hashlib,platform
def housekeeping():
    gc.collect();torch.cuda.empty_cache();sync()
def order(names,j,seed):
    # Williams design. One complete block balances both rank and predecessor.
    k=len(names);assert k%2==0
    names=names.copy()
    random.Random(seed+j//(2*k)).shuffle(names)
    a=[(i+1)//2 if i%2 else -i//2 for i in range(k)]
    line=[names[(n+j)%k] for n in a]
    return line if (j//k)%2==0 else line[::-1]
def status(when):
    q=['index','uuid','name','memory.used','memory.free','temperature.gpu','power.draw','clocks.sm','clocks.mem','utilization.gpu','driver_version']
    z=subprocess.check_output(['nvidia-smi','--query-gpu='+','.join(q),'--format=csv,noheader,nounits']).decode().strip().splitlines()
    record('gpu',when=when,data=[dict(zip(q,[w.strip() for w in row.split(',')])) for row in z],visible=os.getenv('CUDA_VISIBLE_DEVICES'))
def article_ranges(starts,n,ends):
    return [np.searchsorted(ends,[x,x+n-1,x+n,x+n+31],side='right').tolist() for x in starts]
def select(d,starts,n):
    assert all(0<=s<=len(d[0])-n-32 for s in starts)
    t=torch.stack([d[0][s:s+n+32] for s in starts]).cuda()
    return t[:,:n].contiguous(),t[:,n:].contiguous()
def basecall(m,x):return native(m,x)
def build_one(m,b,n,mode):
    return (lambda x:basecall(m,x)) if mode=='native' else build(m,b,n,mode)
def measure(fn,x,mode):
    q=timed(fn,x)
    if mode!='native':
        if hasattr(fn,"swaps"):q.update(swaps=fn.swaps.tolist())
        q.update(ticks=fn.ticks,pack_ms=fn.prepared.elapsed_time(pref),splits=fn.sp)
    return q
def initialize(m,x,names):
    b,n=x.shape
    for mode in names:
        housekeeping()
        torch.cuda.reset_peak_memory_stats()
        start=clock()
        a=build_one(m,b,n,mode)
        sync();setup=clock()-start
        setup_peak=torch.cuda.max_memory_allocated()
        idle=torch.cuda.memory_allocated()
        t=measure(a,x,mode)
        w=measure(a,x,mode)
        row=dict(n=n,b=b,mode=mode,build_s=setup,build_peak_GB=setup_peak/1e9,idle_GB=idle/1e9,cold_ms=t['ms'],warm_ms=w['ms'],peak_GB=w['peak_GB'],cold_peak_GB=t['peak_GB'],ids_repeat=t['ids']==w['ids'])
        print('warm',b,n,mode,round(setup,3),round(w['peak_GB'],2),row['ids_repeat'])
        record('setup',**row)
        del a
    housekeeping()
    paths={}
    # Co-resident timing variants share only immutable weight copies.
    # Measure each variant's setup and peak with all alternatives absent above.
    try:
        for name in names:
            paths[name]=build_one(m,b,n,name)
            if name!='native' and not hasattr(m,'_shared_ws'):m._shared_ws=paths[name].ws
    finally:
        if hasattr(m,'_shared_ws'):del m._shared_ws
    for path in paths.values():path(x)
    sync()
    return paths
def verify_one(m,paths,x,labels,key,times,do_force=False,inspect=False):
    ref=native(m,x,keep=True)
    ids,c,logs=ref
    assert ids.tolist()==times['native']['ids']
    for name,a in paths.items():
        obs=torch.tensor(times[name]['ids'])
        checks=dict(mode=name,greedy_bad=int((obs!=ids).sum()),first_bad=[int(row.nonzero()[0])+1 if row.any() else 0 for row in obs!=ids],**key)
        if name!='native':
            exact=name.startswith(('crew','rep','control','reduce','layout','thin','redo','group2','tuned2','retuned2')) or name in ['siblings','duplicate','solo','wide','wide_dup','off','serial','separate','dense','packed','padded','delta_gate','projection_gate']
            if exact or name=='auto':
                checks['audit']=a.audit(*ref)
                if do_force and name!='serial':
                    checks['forced']=force_audit(a,x,ref)
                    if hasattr(a,'swaps'):checks['exchange']=force_exchange(a,x,ref)
            if inspect and name!='serial':
                trace=activity(a,x)
                checks['slots']=trace.tolist()
                checks['repeat_ids']=torch.equal(a.ids[:,:32].cpu(),obs)
                checks['active']=int((trace>=0).sum());checks['steps']=len(trace)
        record('audit',**checks)
    del ids,c,logs,ref
    z=teacher(m,x,labels)
    for name,a in paths.items():
        y=z if name=='native' else assess(a,x,labels)
        sc=score(y,z,labels)
        record('quality',mode=name,**key,**sc)
    sync()
def bench(m,d,b,n,names,starts,warm,seed=771,verify=True,inspect=True,warm_d=None,trial=False):
    assert trial or len(starts)%len(names)==0
    x,_=select(warm_d if warm_d is not None else d,warm,n)
    paths=initialize(m,x,names)
    status(f'b{b}n{n}_ready')
    for j,st in enumerate(starts):
        key=dict(j=j,b=b,n=n)
        x,y=select(d,st,n)
        stream=order(names,j,seed)
        record('request',**key,starts=st,articles=article_ranges(st,n,d[1]),order=stream,digest=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),target=y.tolist())
        sync()
        rows={}
        for i,name in enumerate(stream):
            q=measure(paths[name],x,name)
            rows[name]=q
            record('timing',order=i,mode=name,**key,**q)
        print('times',b,n,j,[(k,round(v['ms'],1)) for k,v in rows.items()])
        if verify:verify_one(m,paths,x,y,key,rows,do_force=(j in [0,len(starts)-1]),inspect=inspect)
        status(f'b{b}n{n}_{j}')
        report(step=j+1,of=len(starts),m={'request_ms':rows.get('thin4',rows.get('tuned2',rows.get('local_pair_bound',rows.get('off',rows['native']))))['ms']})
    status(f'b{b}n{n}_done')
    del paths
    housekeeping()
