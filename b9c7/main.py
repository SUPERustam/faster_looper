from common import *
import collections
def profile(m,x):
    pairs=collections.defaultdict(list);handles=[]
    def hook(mod,key):
        def start(*args):
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            pairs[key].append((a,b));a.record()
        def end(*args):pairs[key][-1][1].record()
        handles.extend([mod.register_forward_pre_hook(start),mod.register_forward_hook(end)])
    for layer in m.model.layers:
        hook(layer.self_attn,'attention')
        hook(layer.mlp,'mlp')
        for q in ['q','k','v','o']:hook(getattr(layer.self_attn,q+'_proj'),'attn_proj')
        for n in ('input_layernorm','input_layernorm_2','post_attention_layernorm','post_attention_layernorm_2'):hook(getattr(layer,n),'rms')
    hook(m.lm_head,'head')
    c=None
    for phase in ['prefill','decode']:
        pairs.clear()
        z=fwd(m,x,c);sync()
        times={k:round(sum(a.elapsed_time(b) for a,b in v),4) for k,v in pairs.items()}
        print(phase,times);record('profile',phase=phase,shape=list(x.shape),context=z.past_key_values.get_seq_length(),times=times)
        x=z.logits[:,-1].argmax(-1,keepdim=True);c=z.past_key_values
    for h in handles:h.remove()
def trace(m,x):
    tr=collections.defaultdict(list);handles=[]
    def save(key):
        def hook(mod,args,y):tr[key].append(y.detach())
        return hook
    for j in [0,5,11,17,22,23]:
        l=m.model.layers[j]
        for name,mod in [('x',l.input_layernorm),('ff',l.post_attention_layernorm),('out',l),('up',l.mlp.up_proj),('gate',l.mlp.gate_proj),('q',l.self_attn.q_proj)]:
            handles.append(mod.register_forward_hook(save(f'{j}_{name}')))
    handles.append(m.model.norm.register_forward_hook(save('h')))
    handles.append(m.lm_head.register_forward_pre_hook(lambda mod,args:tr['head'].append(args[0])))
    z=fwd(m,x);c=z.past_key_values
    assert len(tr['h'])==4 and len(tr['head'])==1 and torch.equal(tr['head'][0],tr['h'][3][:,-1:])
    assert len(c.key_cache)==96 and all(t.size(2)==x.size(1) for t in c.key_cache+c.value_cache)
    for h in handles:h.remove()
    for j in [0,5,11,17,22,23]:
        for name,ts in [('k',c.key_cache),('v',c.value_cache)]:tr[f'{j}_{name}']=ts[j::24]
    tr={k:torch.stack(v).cpu() for k,v in tr.items()}
    tr['ids']=x.cpu()
    torch.save(tr,out/'trace.pt')
    for key,v in tr.items():
        if key.endswith('_x') or key=='h':
            a=v.float().cuda().flatten(1,2)
            delta=a[1:]-a[:-1]
            print(key,'cos',F.cosine_similarity(a[1:],a[:-1],dim=-1).mean(1).tolist(),'rel', (delta.norm(dim=-1)/a[1:].norm(dim=-1)).mean(1).tolist())
    print('head/pass4 and 96 K,V verified')
@torch.inference_mode()
def run():
    m=load();d=data('train');print(len(d[0]),len(d[1]))
    report(phase='measure',step=0,of=3,unit='workloads')
    for i,(b,n) in enumerate(work):
        x,s=prompts(d,b,n,0)
        x=x[:,:n].cuda()
        vals=[]
        for r in range(5):
            row=timed(lambda x:native(m,x),x)
            record('native',b=b,n=n,r=r,starts=s,**row)
            if r:vals.append(row['ms'])
        print('native',b,n,vals,'decode',row['decode_ms'],'peak',row['peak_GB'])
        report(step=i+1,m={'request_ms':statistics.median(vals)})
        profile(m,x)
    report(phase='trace')
    trace(m,prompts(d,2,512,4000)[0][:,:512].cuda())
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        z=fwd(m,x);fwd(m,z.logits[:,-1].argmax(-1,keepdim=True),z.past_key_values)
    print('backend',[(e.key,e.count) for e in prof.key_averages() if 'attention' in e.key])
run()
