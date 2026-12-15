"""Charge full final prefix layer and fit a draft from known early/final pairs."""
import sys
import torch
import triton
import triton.language as tl
from fast_ouro import decode
from fast_ouro.decode import linear,sdpa,operators
from fast_ouro.norms import rms
from fast_ouro.kernels import _bf

@triton.jit
def _emit(Q,K,V,C,S,QO,KO,KC,VC,SEQ:tl.constexpr,LENGTH:tl.constexpr,
          PITCH:tl.constexpr,EDGE:tl.constexpr):
    row=tl.program_id(0)
    d=tl.arange(0,128)
    pos=(row//16)%SEQ
    base=(row//16)*PITCH+(row%16)*128
    start=((row//(16*SEQ))*16+row%16)*LENGTH*128+pos*128
    c=tl.load(C+pos*128+d).to(tl.float32)
    s=tl.load(S+pos*128+d).to(tl.float32)
    k=tl.load(K+base+d).to(tl.float32)
    v=tl.load(V+base+d)
    kp=tl.load(K+base+(d^64)).to(tl.float32)
    rotated=_bf(_bf(k*c)+_bf(kp*s))
    if not EDGE:
        q=tl.load(Q+base+d).to(tl.float32)
        qp=tl.load(Q+base+(d^64)).to(tl.float32)
        tl.store(QO+row*128+d,_bf(_bf(q*c)+_bf(qp*s)))
        tl.store(KO+row*128+d,rotated)
    tl.store(KC+start+d,rotated)
    tl.store(VC+start+d,v)

class Prefill:
    def __init__(self,m,b,c,banks,mode,stream,head):
        assert mode==1
        self.size=b,c
        assert len(m.model.layers)==24 and not m.model.has_sliding_layers
        self.cache_type=sys.modules[type(m.model).__module__].UniversalTransformerCache
        self.rows=[[t[:,:,:c] for t in bank.rows] for bank in banks]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.inputs=torch.zeros((b,c),device='cuda',dtype=torch.long)
            ops=operators(m)
            sample=m.model.embed_tokens(self.inputs)
            theta=torch.arange(c,device='cuda')[None]
            co,si=m.model.rotary_emb(sample,theta)
            self.co=co.contiguous()
            self.si=si.contiguous().clone()
            self.si[:,:,:64].neg_()
            del sample
            def body():
                if mode==0:
                    decode.write_prefix(m,self.inputs,banks)
                    return
                h=m.model.embed_tokens(self.inputs)
                landmarks=[]
                for j in range(96):
                    i=j%24
                    w,q,k,v,o,w2,w3,g,u,z,w4=ops[i]
                    a=rms(h,w)
                    edge=False
                    if mode==2 and not edge:
                        Q,K,V=linear(a,m.row_views[i][0]).chunk(3,-1)
                    else:
                        K,V=linear(a,k),linear(a,v)
                        Q=K if edge else linear(a,q)
                    qo=torch.empty_like(h);ko=torch.empty_like(h)
                    kc=banks[0].rows[j];vc=banks[1].rows[j]
                    _emit[(b*c*16,)](Q,K,V,self.co,self.si,qo,ko,kc,vc,c,kc.shape[2],K.stride(1),edge,
                                      num_warps=1,enable_fp_fusion=False)
                    if edge:return
                    def view(t):return t.view(b,c,16,128).transpose(1,2)
                    y=sdpa(view(qo),view(ko),view(V),scale=128**-.5,is_causal=True,enable_gqa=True)
                    h=h+rms(linear(y.transpose(1,2).contiguous().view_as(h),o),w2)
                    a=rms(h,w3)
                    gate,up=(linear(a,m.row_views[i][1]).chunk(2,-1) if mode==2 else (linear(a,g),linear(a,u)))
                    val=m.model.layers[i].mlp.act_fn(gate)*up
                    h=h+rms(linear(val,z),w4)
                    if i==23:
                        h=rms(h,m.model.norm.weight)
                        landmarks.append(h[:,-64:].float())
                head.fit(landmarks)
            body()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):body()
        torch.cuda.current_stream().wait_stream(stream)
    def __call__(self,ids):
        assert ids.shape==self.size
        self.inputs.copy_(ids)
        self.graph.replay()
        cache=self.cache_type(96)
        cache.key_cache[:]=self.rows[0]
        cache.value_cache[:]=self.rows[1]
        cache._seen_tokens=self.size[1]
        return cache
