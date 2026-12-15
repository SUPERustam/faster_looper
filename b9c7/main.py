from sibling import *
@torch.inference_mode()
def trial(b,n,w):
    f=base/'traces'/('validation0_0.pt' if n==8192 else 'validation0_1.pt')
    t=torch.load(f,mmap=True,weights_only=True)
    rep=lambda u:u[:16].cuda().transpose(0,1).repeat_interleave(b,0).contiguous()
    q=rep(t['q'])
    def init(k):
        x=rep(k)
        full=x[:,:,:n].contiguous()
        tail=F.pad(x[:,:,n:],(0,0,0,1)).unsqueeze(2).repeat(1,1,w,1,1)
        tail[:,:,1:,:,::3]*=-1
        ref=torch.cat([full[:,:,None].expand(-1,-1,w,-1,-1),tail],3).permute(0,2,3,1,4).flatten(0,1).contiguous()
        return full,tail,ref
    k,kt,kr=init(t['k']);v,vt,vr=init(t['v'])
    ops={k:Partials(b,n,w,k=='factor') for k in ['factor','duplicate']}
    sp=ops['factor'].sp
    errors={k:0 for k in ops}
    native_bad=0
    for j in range(31):
        u=q[:,:,j:j+1].repeat(1,1,w,1)
        u[:,:,1:]=torch.randn_like(u[:,:,1:])*1.5
        lens=torch.full((4*b,),j+1,device='cuda',dtype=torch.int32)
        ref=flash_attn_with_kvcache(u.transpose(1,2).reshape(4*b*w,1,16,128).contiguous(),kr,vr,cache_seqlens=(n+lens).repeat_interleave(w),num_splits=sp)
        ref=ref.view(4*b,w,16,128).transpose(1,2).contiguous()
        if b==1:native_bad+=int((ref[:,:,0].view(torch.int16)!=rep(t['y'])[:,:,j].view(torch.int16)).sum())
        for name,op in ops.items():
            op.lengths(lens)
            z=op(u,k,v,kt,vt)
            err=int((z.view(torch.int16)!=ref.view(torch.int16)).sum())
            if j==0:print('check',name,n,b,w,err,float((z-ref).abs().max()))
            errors[name]+=err
    print('split',sp,'errors',errors,'native',native_bad)
    record('bits',b=b,n=n,w=w,total=ref.numel()*31,native_bad=native_bad if b==1 else None,bad=errors)
    if any(errors.values()):return max(errors.values())
    for active in [4,2]:
        lengths=lens.clone()
        lengths[active*b:]=0
        graphs={}
        for name,op in ops.items():
            op.lengths(lengths)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(16):z=op(u,k,v,kt,vt)
            graphs[name]=(g,z)
        for repid in range(8):
            for name in (['factor','duplicate'] if repid%2==0 else ['duplicate','factor']):
                g=graphs[name][0];g.replay()
                s,e=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                s.record()
                for _ in range(8):g.replay()
                e.record();sync()
                record('kernel',n=n,b=b,w=w,active=active,mode=name,j=repid,us=s.elapsed_time(e)*1000/128)
    return 0
torch.manual_seed(389)
report(phase='audit',step=0,of=3)
for j,(b,n) in enumerate([work[1],work[0],work[2]]):
    count=trial(b,n,2)
    report(step=j+1,m={'mismatches':count})
