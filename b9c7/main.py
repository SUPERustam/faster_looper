from wave import *
from torch.nn.attention import sdpa_kernel,SDPBackend
worker=int(sys.argv[1])
@torch.inference_mode()
def run():
    m=load();d=data('train')
    b,n=work[min(worker,2)]
    if worker==3:torch.use_deterministic_algorithms(True,warn_only=True)
    x=prompts(d,b,n,28610)[0][:,:n].cuda()
    sdpa=F.scaled_dot_product_attention
    stats={}
    def add(key,a,z):
        stats.setdefault(key,[]).append((a!=z).sum())
    def replay(q,k,v,**kw):
        y=sdpa(q,k,v,**kw)
        if q.size(2)!=1:return y
        end=k.size(2);cap=n+32
        pad=lambda t:F.pad(t,(0,0,0,cap-end))
        kk,vv=pad(k),pad(v)
        mk=(torch.arange(cap,device='cuda')<end)
        mask=torch.zeros(b,1,1,cap,dtype=q.dtype,device='cuda').masked_fill_(~mk,-float('inf'))
        add('repeat',y,sdpa(q,k,v,**kw))
        add('mask',y,sdpa(q,kk,vv,attn_mask=mask))
        add('stride',y,sdpa(q,kk[:,:,:end],vv[:,:,:end]))
        add('plain',y,sdpa(q,k,v))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            ff=sdpa(q,k,v)
            add('flash_repeat',ff,sdpa(q,k,v))
            add('flash_stride',ff,sdpa(q,kk[:,:,:end],vv[:,:,:end]))
            add('vs_flash',y,ff)
        if not hasattr(replay,'broken'):
            try:
                cuq=torch.arange(b+1,device='cuda',dtype=torch.int32)
                a=torch.ops.aten._flash_attention_forward(q.squeeze(2),kk.transpose(1,2).contiguous().view(-1,16,128),vv.transpose(1,2).contiguous().view(-1,16,128),cuq,cuq*cap,1,cap,0.,False,False,seqused_k=torch.full((b,),end,device='cuda',dtype=torch.int32))[0]
                add('varlen',ff.squeeze(2),a)
            except Exception as e:
                replay.broken=True;print(worker,'varlen unavailable',str(e)[:160])
        return y
    F.scaled_dot_product_attention=replay
    z=fwd(m,x)
    ids=z.logits[:,-1].argmax(-1,keepdim=True)
    for i in range(3):
        z=fwd(m,ids,z.past_key_values)
        ids=z.logits[:,-1].argmax(-1,keepdim=True)
    F.scaled_dot_product_attention=sdpa
    for key,v in stats.items():
        t=torch.stack(v)
        print(worker,key,int(t.sum()),int((t!=0).sum()),len(v))
        record('diag'+str(worker),method=key,values=int(t.sum()),calls=int((t!=0).sum()),total=len(v))
    for k in ['normal','flash']:
        if k=='flash':torch.backends.cuda.enable_cudnn_sdp(False)
        a=native(m,x,steps=6,keep=True)
        z=native(m,x,steps=6,keep=True)
        print(worker,k,'native-repeat',int((torch.stack(a[2])!=torch.stack(z[2])).sum()),[int((y!=u).sum()) for y,u in zip(a[2],z[2])])
    print('done',worker)
run()
