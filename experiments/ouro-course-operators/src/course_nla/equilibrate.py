"""Reversible dyadic scaling and sparse exception accounting.
Test the exponent window before paying for a specialized exact multiply.
"""
import torch
from tracebank import now,load

def fields(W):
    a=W.contiguous().view(torch.int16).to(torch.int32)
    return ((a>>7)&255),((a>>8)&128)|(a&127)

def table_columns(E,bits):
    # Choose the narrowest admissible low endpoint per column by covering as
    # many observed exponent entries as possible. Integer powers shift the
    # whole column, so the inverse can be charged once on each RHS.
    width=1<<bits
    H=torch.zeros((256,E.size(1)),device=E.device,dtype=torch.int32)
    H.scatter_add_(0,E.long(),torch.ones_like(E))
    c=torch.nn.functional.pad(H.cumsum(0,dtype=torch.int32),(0,0,1,0))
    counts=c[width:]-c[:-width]
    base=counts.sum(1).argmax().int()
    col=counts.argmax(0).int()
    # Ignore tiny intervals far from representable normalized powers.
    col=torch.where(E.amax(0)==0,base,col)
    return base,col

def trial(W,bits,kind,base,col,E,M):
    h,w=W.shape
    if kind=='global':
        lower=base;meta=8
    elif kind=='columns':
        lower=col;meta=8*w
    else:
        # Alternating dyadic infinity equilibration bounds the largest value
        # on each row and column. The residual exceptions lie below the window.
        top=col+(1<<bits)-1
        row=(E-top).amax(1)
        col2=(E-row[:,None]).amax(0)
        lower=row[:,None]+col2[None,:]-(1<<bits)+1
        meta=16*(h+w)
    d=E-lower
    mask=(d<0)|(d>=(1<<bits))
    bad=mask.sum().item()
    # Sparse format retains 32-bit flat index and full 8-bit exponent.
    # Sign and fraction are always kept verbatim, including signed zeros.
    codes=d&((1<<bits)-1)
    if bits==4:
        packed=(codes[:,::2]+16*codes[:,1::2]).to(torch.uint8)
        codes=torch.stack((packed&15,packed>>4),-1).flatten(1).int()
    elif bits==3:
        # Eight 3-bit exponents in three bytes.
        shifts=3*torch.arange(8,device=W.device,dtype=torch.int32)
        word=(codes.view(h,-1,8)<<shifts).sum(2,dtype=torch.int32)
        buf=[((word>>k)&255).to(torch.uint8) for k in (0,8,16)]
        restored=buf[0].int()+(buf[1].int()<<8)+(buf[2].int()<<16)
        codes=((restored[:,:,None]>>shifts)&7).reshape(h,w)
    idx=mask.reshape(-1).nonzero().flatten().int()
    side=E.flatten()[idx.long()].to(torch.uint8)
    recovered=codes+lower
    recovered.view(-1).index_copy_(0,idx.long(),side.int())
    raw=(((M&128)<<8)|(recovered<<7)|(M&127)).short()
    errors=int((raw!=W.contiguous().view(torch.int16)).sum())
    assert errors==0
    return dict(exceptions=bad,error_words=errors,exception_rate=bad/W.numel(),
        bpp=8+bits+(meta+bad*40)/W.numel(),affected_16=float(mask.reshape(-1,16).any(-1).float().mean()),
        block16_bpp=8+bits+(meta+mask.reshape(-1,16).any(-1).sum().item()*16*16)/W.numel())

def evaluate(m,tok,job,out,step):
    results=[];totals={}
    # Numeric conformance on all 65,536 BF16 patterns including subnormals,
    # nonfinite words, signed zero, large and small magnitude.
    sample=torch.arange(65536,device='cuda').short().view(torch.bfloat16).reshape(256,256)
    def run(W):
        E,M=fields(W)
        info={}
        for bits in (3,4):
            t=now()
            base,col=table_columns(E,bits)
            for k in ['global','columns','two_sided']:
                info[k+str(bits)]=trial(W,bits,k,base,col,E,M)
            info['setup_ms'+str(bits)]=now()-t
        return info
    edge=run(sample)
    step()
    for i in job['layers']:
        layer=m.model.layers[i]
        ops=dict(down=layer.mlp.down_proj.weight,gate=layer.mlp.gate_proj.weight,
                 up=layer.mlp.up_proj.weight,Q=layer.self_attn.q_proj.weight,
                 K=layer.self_attn.k_proj.weight,V=layer.self_attn.v_proj.weight,
                 O=layer.self_attn.o_proj.weight)
        for k,W in ops.items():
            rec=run(W)
            results.append(dict(layer=i,operation=k,words=W.numel(),stats=rec))
            for method,r in rec.items():
                if isinstance(r,dict):totals[method]=totals.get(method,0)+r['bpp']*W.numel()
        print('BITS',i,'down',{k:round(z['bpp'],5) for k,z in results[-7]['stats'].items() if isinstance(z,dict)})
        step()
    total=sum(x['words'] for x in results)
    mean={k:y/total for k,y in totals.items()}
    plain=min(mean['global3'],mean['global4'])
    best=min(v for k,v in mean.items() if not k.startswith('global'))
    return dict(cases=results,edge=edge,weighted_bits=mean,metrics=dict(global_bits=plain,scaled_bits=best,
          extra_pct=100*(1-best/plain),dense_pct=100*(1-best/16),words=total,
          error_words=sum(v['error_words'] for z in results for v in z['stats'].values() if isinstance(v,dict))),
          scope='Exact bit round trips. Modelled storage includes metadata and flat exceptions, not memory transaction granularity or kernel latency. The global control already provides a lossless low-bit format. Loaded BF16 words must reproduce original accumulation order for full decoder parity.')
