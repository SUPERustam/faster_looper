from querymetric import *
@torch.inference_mode()
def run():
    report(phase='calibrate')
    m=load();f=fixed_factors()
    def trace(label):
        t=torch.load(base/'traces'/(label+'.pt'),mmap=True,weights_only=True)
        q,tok=queries(m,t['prompt'].cuda())
        assert torch.equal(t['gen'][:,0],tok.cpu())
        return q[torch.arange(24,device=q.device)[:,None],0,t['heads'].cuda()].flatten(0,1).contiguous().float()
    q={f'validation{j}_{i}':trace(f'validation{j}_{i}') for j in range(4) for i in [0,1,2]}
    torch.save(q,out/'q.pt')
    report(phase='audit',step=0,of=12)
    for j in range(4):
        for i in [0,1,2]:
            lab=f'validation{j}_{i}'
            v=query_screen(lab,read_trace(lab),f,q[lab],q[f'validation{(j+1)%4}_{i}'])
            report(step=3*j+i+1,m={'relative_error':v})
run()
