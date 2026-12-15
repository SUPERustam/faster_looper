from peerwave import *
import gc
def ordered(k):
    seq=['single','shared','native','repeat']
    out=[seq[(j+k)%4] for j in [0,1,-1,2]]
    return out if k<4 else out[::-1]
@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision('highest')
    for name in ['tiny','qwen']:
        report(phase=name,step=0,of=8)
        torch.cuda.empty_cache();sync();clockstart=clock()
        net=Peer(name);sync()
        settings=dict(name=name,repo=net.repo,rev=net.sha,model=type(net.m).__name__,tokenizer=type(net.tokenizer).__name__,
                      total=sum(p.numel() for p in net.m.parameters()),n=net.n,stages=net.stages,layers=net.depth,load=clock()-clockstart,
                      dtype='float32',precision=torch.get_float32_matmul_precision(),cache=False,attention='PyTorch SDPA automatic',torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__)
        print(settings);record('settings',**settings)
        n=net.n;d=net.dataset('validation')
        warm=d[0][800:800+n][None].cuda()
        def build(mode):
            if mode=='native':return lambda x:peer_native(net,x)
            a=PeerWave(net,1 if mode=='single' else 2,mode!='repeat')
            a.reset(warm);a.capture();return a
        for mode in ordered(0):
            gc.collect();torch.cuda.empty_cache();sync()
            clockstart=clock()
            a=build(mode);sync();cold=clock()-clockstart
            q=timed(a,warm);w=timed(a,warm)
            record('setup',name=name,mode=mode,cold=cold,cold_ms=q['ms'],warm_ms=w['ms'],peak_GB=w['peak_GB'],repeat=q['ids']==w['ids'])
            print(name,mode,cold,q['ms'],w['ms'])
            del a
        paths={s:build(s) for s in ordered(0)}
        for path in paths.values():path(warm)
        for j in range(8):
            start=len(d[0])//8*j+2291
            x=d[0][start:start+n][None].cuda();labels=d[0][start+n:start+n+32][None].cuda()
            key=dict(name=name,n=n,j=j,start=start,articles=np.searchsorted(d[1],[start,start+n-1,start+n,start+n+31],side='right').tolist())
            times={}
            for i,mode in enumerate(ordered(j)):
                a=paths[mode]
                z=timed(a,x);times[mode]=z
                if mode!='native':z.update(ticks=a.ticks,swaps=int(a.swaps))
                record('timing',**key,order=i,mode=mode,**z)
            ids,_,logits=generate(net,x)
            assert ids.tolist()==times['native']['ids']
            _,att,_=traces(net,torch.cat([x,ids[:,:31].cuda()],1))
            _,_,teacher=generate(net,x,labels)
            for mode,a in paths.items():
                chk=dict(bad=0)
                if mode!='native':
                    chk=a.audit(ids,logits,att)
                    if j in [0,7]:
                        a(x,bad=(int(ids[0,1])+1)%a.vocab)
                        chk['forced']=a.audit(ids,logits,att)
                    y=a(x,labels=labels)[2]
                else:y=teacher
                record('audit',**key,mode=mode,**chk)
                sc=qmetrics(y,teacher,labels)
                record('quality',**key,mode=mode,**sc,target=labels.tolist())
                print(name,j,mode,round(times[mode]['ms'],2),chk.get('ticks'),chk.get('swaps'),chk['bad'],chk.get('kv_maxerr'),sc['agree'],sc['maxerr'])
            report(step=j+1,m={'request_ms':times['shared']['ms']})
            del att,logits,teacher,y
        del net,paths,a,path
run()
