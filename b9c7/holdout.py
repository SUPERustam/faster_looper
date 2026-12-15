from bench import *
def selected(b,trade=False):
    if trade:return ['native','off','auto','local_pair_bound','local_mean_bound','local_pair_mass','local_anchor_bound','pair']
    base=['native','serial','separate','off','control']
    return base+(['thin4','redo4','reduce4'] if b==1 else ['tuned2','retuned2','group2'])
def design(length,N=24):
    # A block is one long prompt and five short prompts with 32 labels each.
    # Cyclically redistribute the four batch entries to separate source contexts.
    span=8192+32+5*(512+32)
    width=length//N
    g=random.Random(137053)
    if width>=span:
        starts=[j*width+g.randrange(width-span+1) for j in range(N)]
        short=lambda j,i:starts[j]+8224+i*544
    else:
        # Keep targets disjoint even if the tokenizer produces fewer tokens.
        width=(length-8192)//N
        assert width>=6*544
        starts=[j*width+g.randrange(width-6*544+1) for j in range(N)]
        short=lambda j,i:starts[j]+8224+i*544
    v={(1,8192):[[s] for s in starts],(1,512):[[short(j,0)] for j in range(N)],
       (4,512):[[short((j+6*i)%N,i+1) for i in range(4)] for j in range(N)]}
    positions=[x+n+t for (b,n),lines in v.items() for line in lines for x in line for t in range(32)]
    assert len(set(positions))==N*6*32 and max(positions)<length
    allrows=sorted((x,x+n+32) for (b,n),lines in v.items() for line in lines for x in line)
    disjoint=all(y<=z for (_,y),(z,_) in zip(allrows,allrows[1:]))
    record('design',length=length,requests_per_shape=N,targets=len(positions),contexts_disjoint=disjoint,seed=137053)
    return v
def versions():
    import flash_attn,triton,platform
    q=dict(platform=platform.platform(),flash=flash_attn.__version__,triton=triton.__version__,cudnn=torch.backends.cudnn.version(),
             cap=torch.cuda.get_device_capability(),SMs=torch.cuda.get_device_properties(0).multi_processor_count,stream=int(torch.cuda.current_stream().cuda_stream))
    print(q);record('software',**q)
    return q
@torch.inference_mode()
def confirm(trial=False,trade=False,count=24,seed=330049):
    status('cold');versions();m=load();train=data('train')
    d=train if trial else data('test')
    starts=design(len(d[0]))
    for b,n in work:
        phase=('lossy' if trade else 'exact')+str(b)+'x'+str(n)
        report(phase=phase,step=0,of=count)
        names=selected(b,trade)
        warm=[4096+22683*t for t in range(b)]
        lines=starts[b,n][:count]
        print(phase,'starts',lines,flush=True)
        bench(m,d,b,n,names,lines,warm,seed=seed+b+n,verify=True,inspect=True,warm_d=train,trial=trial)
    status('final')
