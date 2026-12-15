from isocontrol import *
@torch.inference_mode()
def run():
    report(phase='audit',step=0,of=12)
    f=fixed_factors()
    for j in range(4):
        for ix in [0,1,2]:
            label=f'validation{j}_{ix}'
            t=read_trace(label)
            t0=clock();control(t,label,f);sync()
            print(label,'seconds',clock()-t0)
            report(step=3*j+ix+1,m={'elapsed_s':clock()-t0})
run()
