from sweep import *
@torch.inference_mode()
def run():
    status('cold')
    m=load();d=data('validation')
    report(phase='operands')
    projections(m)
    names=['native','control','thin2','thin4','redo4','reduce4']
    for n in [8192,512]:
        report(phase='audit'+str(n),step=0,of=len(names))
        rng=random.Random(434123+n)
        step=(len(d[0])-n-33)//len(names)
        starts=[[step*j+rng.randrange(step)] for j in range(len(names))]
        print('validation starts',starts,len(d[0]),len(d[1]))
        bench(m,d,1,n,names,starts,[3171],seed=4988+n)
run()
