from bench import *
@torch.inference_mode()
def run():
    status('cold')
    m=load();d=data('validation')
    report(phase='audit',step=0,of=12)
    names=['native','off','auto','local_pair_bound','local_pair_mass','local_mean_bound']
    rng=random.Random(31013)
    step=(len(d[0])-8192-33)//12
    starts=[[step*j+rng.randrange(step)] for j in range(12)]
    print('validation starts',starts,len(d[0]),len(d[1]))
    bench(m,d,1,8192,names,starts,[9008],seed=24210)
run()
