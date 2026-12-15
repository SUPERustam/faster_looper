from wave import *
from flash_attn import flash_attn_with_kvcache as fa
worker=int(sys.argv[1])
@torch.inference_mode()
def run():
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    m=load();d=data('train')
    b,n=work[worker%3]
    x=prompts(d,b,n,28610)[0][:,:n].cuda()
    sdpa=F.scaled_dot_product_attention
    stats={}
    def add(key,a,z):
        stats.setdefault(key,[]).append((a!=z).sum())
    count=0
    def replay(q,k,v,**kw):
        nonlocal count
        y=sdpa(q,k,v,**kw)
        if q.size(2)!=1:return y
        count+=1
        if count%4:return y
        end=k.size(2);cap=n+32
        pad=lambda t:F.pad(t.transpose(1,2).contiguous(),(0,0,0,0,0,cap-end))
        kk,vv=pad(k),pad(v)
        z=q.transpose(1,2).contiguous()
        r=torch.full((b,),end,device='cuda',dtype=torch.int32)
        for sp in range(0,(22 if n==8192 else 7)):
            a=fa(z,kk,vv,cache_seqlens=r,num_splits=sp)
            add('splits'+str(sp),y.transpose(1,2),a)
        if count%24==0:
            kk=kk.repeat(4,1,1,1);vv=vv.repeat(4,1,1,1)
            for sp in range(0,(22 if n==8192 else 7)):
                a=fa(z.repeat(4,1,1,1),kk,vv,cache_seqlens=r.repeat(4),num_splits=sp)
                add('fused'+str(sp),y.transpose(1,2),a[:b])
        return y
    z=fwd(m,x)
    if worker==3:
        def make(mod,name):
            def callback(mod,args,y):
                a=args[0]
                for r in [4,16]:
                    aa=a.repeat(r,1,1)
                    zz=mod.forward(aa)
                    add(name+str(r),y,zz[:b])
            mod.register_forward_hook(callback)
        for l in m.model.layers:
            make(l.input_layernorm,'rms');make(l.post_attention_layernorm_2,'rms2')
            make(l.mlp.down_proj,'down');make(l.self_attn.q_proj,'q');make(l.mlp.act_fn,'silu')
    else:F.scaled_dot_product_attention=replay
    for i in range(5 if worker!=3 else 14):
        ids=z.logits[:,-1].argmax(-1,keepdim=True)
        z=fwd(m,ids,z.past_key_values)
    F.scaled_dot_product_attention=sdpa
    for key,v in stats.items():
        t=torch.stack(v)
        record('diag'+str(worker),method=key,values=int(t.sum()),calls=int((t!=0).sum()),total=len(v))
    print(worker,'native flash',b,n,{k:int(torch.stack(v).sum()) for k,v in stats.items()})
run()
