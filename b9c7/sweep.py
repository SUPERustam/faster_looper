from bench import *
def projections(m):
    # Collect equal BF16 operands from all 96 native block calls.
    x=prompts(data('train'),4,512,22432)[0][:,:512].cuda()
    z=fwd(m,x)
    groups=[];handles=[]
    for j,l in enumerate(m.model.layers):
        a=l.self_attn;u=l.mlp
        for key,parts in [('qkv',[a.q_proj,a.k_proj,a.v_proj]),('o',[a.o_proj]),('gateup',[u.gate_proj,u.up_proj]),('down',[u.down_proj])]:
            entries=[]
            groups.append((key,j,parts,entries))
            handles.append(parts[0].register_forward_pre_hook(lambda module,args,entries=entries:entries.append(args[0].detach().view(4,-1))))
    h=[]
    handles.append(m.lm_head.register_forward_pre_hook(lambda module,args:h.append(args[0].detach().view(4,-1))))
    for _ in range(16):
        z=fwd(m,z.logits[:,-1].argmax(-1,keepdim=True),z.past_key_values)
    for it in handles:it.remove()
    del z
    groups.append(('vocab',-1,[m.lm_head],h))
    sizes=[4,8,12,16,20,24,28,32,48,64]
    totals={}
    for key,j,parts,entries in groups:
        w=torch.cat([p.weight for p in parts])
        u=torch.cat(entries)
        ref=torch.cat([torch.cat([p(v) for p in parts],1) for v in entries])
        for r in sizes:
            count=len(u)//r
            out=torch.cat([F.linear(v,w) for v in u[:r*count].split(r)])
            delta=ref[:len(out)].view(torch.int16)!=out.view(torch.int16)
            changed=int(delta.sum())
            a=totals.setdefault((key,r),[0,0]);a[0]+=changed;a[1]+=out.numel()
            record('wider',layer=j,matrix=key,rows=r,changed=changed,total=out.numel())
    for k in ['qkv','o','gateup','down','vocab']:
        print('projection',k,[(r,totals[k,r][0]) for r in sizes])
    del groups,entries,h
    housekeeping()

