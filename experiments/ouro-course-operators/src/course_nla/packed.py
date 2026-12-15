"""Optimistic traffic test. Decode every ordinary word inside a tiled GEMV.
Exception patch is verified offline, deliberately free in the timing screen.
"""
import torch,triton,statistics,random
import triton.language as tl
from tracebank import load,now
from equilibrate import fields,table_columns

def pack(W,bits,scaling):
    e,m=fields(W)
    base,col=table_columns(e,bits)
    lo=(base if scaling=='global' else col).view(-1).to(torch.uint8)
    d=e-lo
    mask=(d<0)|(d>=2**bits)
    idx=mask.flatten().nonzero().flatten().int()
    correction=e.flatten()[idx.long()].byte()
    code=d&((1<<bits)-1)
    w=8 if bits==3 else 2
    shifts=bits*torch.arange(w,device=W.device,dtype=torch.int32)
    u=(code.reshape(-1,w)<<shifts).sum(1,dtype=torch.int32)
    streams=[(u>>k).byte() for k in range(0,bits*w,8)]
    raw=sum(x.int()<<(8*i) for i,x in enumerate(streams))
    unc=((raw[:,None]>>shifts)&((1<<bits)-1)).reshape_as(m)+lo
    vals=lambda t:(((m&128)<<8)|(t<<7)|(m&127)).short()
    oracle=vals(unc).view(torch.bfloat16)
    unc.flatten().index_copy_(0,idx.long(),correction.int())
    assert torch.equal(vals(unc),W.view(torch.int16))
    return (m.byte(),*streams,*([streams[0]]*(3-len(streams))),lo),idx.numel(),oracle

@triton.jit
def _gemm(X,W,P0,P1,P2,L,Y,B:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
          BN:tl.constexpr,BK:tl.constexpr,EXP:tl.constexpr,COL:tl.constexpr):
    ii=tl.arange(0,16)
    jj=tl.program_id(0)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.full((16,BN),0.,tl.float32)
    if EXP!=0 and not COL:
        offset=tl.load(L).to(tl.int32)
    for k in range(0,K,BK):
        x=tl.load(X+ii[:,None]*K+k+kk[None,:],ii[:,None]<B,0.)
        q=tl.load(W+jj[:,None]*K+k+kk[None,:])
        if EXP==0:
            w=q
        else:
            if EXP==3:
                loc=jj[:,None]*(K//8)+k//8+tl.arange(0,BK//8)[None,:]
                word=tl.load(P0+loc).to(tl.int32)+(tl.load(P1+loc).to(tl.int32)<<8)+(tl.load(P2+loc).to(tl.int32)<<16)
                d=tl.reshape((word[:,:,None]>>(3*tl.arange(0,8)[None,None,:]))&7,(BN,BK))
            else:
                loc=jj[:,None]*(K//2)+k//2+tl.arange(0,BK//2)[None,:]
                word=tl.load(P0+loc).to(tl.int32)
                d=tl.reshape((word[:,:,None]>>(4*tl.arange(0,2)[None,None,:]))&15,(BN,BK))
            if COL:
                exponent=d+tl.load(L+k+kk).to(tl.int32)[None,:]
            else:
                exponent=d+offset
            mant=q.to(tl.int32)
            w=(((mant&128)<<8)|(exponent<<7)|(mant&127)).to(tl.int16).to(tl.bfloat16,bitcast=True)
        acc=tl.dot(x,tl.trans(w),acc)
    tl.store(Y+ii[:,None]*N+jj[None,:],acc,ii[:,None]<B)

def multiply(x,buf,N,layout,exp=0,col=False):
    bn,bk,warps,stages=layout
    y=x.new_empty((len(x),N))
    _gemm[(N//bn,)](x,*buf,y,len(x),N,x.size(1),bn,bk,exp,col,num_warps=warps,num_stages=stages)
    return y

def probe(funcs,stream,reps,seed):
    graphs={}
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for tag,fn in funcs.items():
            fn()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):fn()
            graphs[tag]=g
        rng=random.Random(seed)
        stats={k:[] for k in graphs}
        for block in range(9):
            order=list(graphs)
            rng.shuffle(order)
            for k in order:
                g=graphs[k];g.replay()
                t0,t1=(torch.cuda.Event(enable_timing=True) for i in range(2))
                t0.record()
                for _ in range(reps):g.replay()
                t1.record();t1.synchronize()
                stats[k].append(1000*t0.elapsed_time(t1)/reps)
    torch.cuda.current_stream().wait_stream(stream)
    return stats

def evaluate(m,tok,job,out,step):
    state=load(job,'kv_validation_1_512_0.pt')[0]['ff'].reshape(-1,2048).contiguous()
    layer=m.model.layers[0]
    h=state[:8]
    activation=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
    stream=torch.cuda.Stream()
    results=[]
    step()
    for part in ('down','gateup'):
        mats=[]
        for i in job['layers']:
            ff=m.model.layers[i].mlp
            W=ff.down_proj.weight if part=='down' else torch.cat([ff.gate_proj.weight,ff.up_proj.weight])
            mats.append(W)
        n,d=mats[0].shape
        encoded={};bad={};setup={};oracle={}
        for bits,mode in [(3,'columns'),(3,'global'),(4,'global')]:
            key=mode+str(bits)
            t=now()
            v=[pack(w,bits,mode) for w in mats]
            setup[key]=now()-t
            encoded[key]=[e[0] for e in v]
            oracle[key]=v[0][2]
            bad[key]=sum(e[1] for e in v)
            del v
        encoded['raw0']=[(w,w,w,w,w) for w in mats]
        oracle['raw0']=mats[0]
        step()
        for b in (1,4,8):
            x=(activation if part=='down' else h)[:b]
            dense=lambda:[torch.nn.functional.linear(x,w) for w in mats]
            funcs={'cublas':dense}
            deviations={}
            for key,buf in encoded.items():
                for j,lay in enumerate(job['layouts']):
                    tag=key+'_'+str(j)
                    def run(buf=buf,key=key,lay=lay):
                        return [multiply(x,one,n,lay,int(key[-1]),key.startswith('columns')) for one in buf]
                    funcs[tag]=run
                    test=run()[0]
                    target=torch.nn.functional.linear(x,oracle[key])
                    deviations[tag]=dict(vs_unpatched_dense=int((target!=test).sum()),vs_true=int((test!=torch.nn.functional.linear(x,mats[0])).sum()))
            samples=probe(funcs,stream,job['reps'],job['seed']+b)
            times={k:statistics.median(v)/len(mats) for k,v in samples.items()}
            base=times['cublas']
            best={k:min(v for name,v in times.items() if name.startswith(k+'_')) for k in encoded}
            savings={k:100*(1-v/base) for k,v in best.items()}
            print('PACK',part,b,round(base,3),{k:round(v,3) for k,v in best.items()})
            results.append(dict(operation=part,b=b,n=n,d=d,baseline_us=base,best_us=best,
                   saving_pct=savings,setup_ms=setup,exceptions=bad,unpatched_disagreement=deviations,
                   medians_us=times,bank_samples_us=samples))
            step()
    return dict(cases=results,metrics=dict(best_scaled=max(x['saving_pct']['columns3'] for x in results),
            best_global=max(max(x['saving_pct'][k] for k in ('global3','global4')) for x in results),
            compressed_wins=sum(max(v for k,v in x['saving_pct'].items() if k!='raw0')>0 for x in results),
            words=sum(x['n']*x['d'] for x in results[::3])*len(mats),roundtrip_errors=0),
            scope='Nine interleaved device-event blocks over different weights. Components only. Input from layer 0 held constant. Exception recovery verified separately but omitted from each product. The output of unpatched kernels cannot be substituted into the decoder.')
