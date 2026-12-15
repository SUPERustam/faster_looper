from transfer import *
@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision('highest')
    for name in ['tiny','qwen']:
        report(phase=name,step=0,of=4)
        torch.cuda.empty_cache();sync();clockstart=clock()
        net=Peer(name);sync()
        settings=dict(name=name,repo=net.repo,rev=net.sha,model=type(net.m).__name__,tokenizer=type(net.tokenizer).__name__,
                      total=sum(p.numel() for p in net.m.parameters()),n=net.n,stages=net.stages,layers=net.depth,load=clock()-clockstart,
                      dtype='float32',precision=torch.get_float32_matmul_precision(),cache=False,attention='PyTorch SDPA automatic',torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__)
        print(settings);record('settings',**settings)
        n=net.n;d=net.dataset('validation')
        cold=timed(lambda x:peer_native(net,x),d[0][800:800+n][None].cuda())
        record('cold',name=name,**cold)
        for j in range(4):
            start=len(d[0])//4*j+5281
            x=d[0][start:start+n][None].cuda();labels=d[0][start+n:start+n+32][None].cuda()
            key=dict(name=name,n=n,j=j,start=start,articles=np.searchsorted(d[1],[start,start+n-1,start+n,start+n+31],side='right').tolist())
            z=timed(lambda xx:peer_native(net,xx),x)
            print('native',name,j,z['ms'],z['decode_ms'])
            record('timing',**key,**z)
            ids,_,logits=generate(net,x)
            if j==0:inspect(net,x,logits,ids,key)
            _,_,teacher=generate(net,x,labels)
            sc=qmetrics(teacher,teacher,labels)
            record('quality',**key,**sc,target=labels.tolist(),greedy_repeat_bad=int((torch.tensor(z['ids'])!=ids).sum()))
            report(step=j+1,m={'request_ms':z['ms']})
        del net
run()
