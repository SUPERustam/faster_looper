from quality import *
from diagfit import diagonal_fit
from diagpanel import Diagonal
@torch.inference_mode()
def run():
    import gc
    diagonal_fit();gc.collect();torch.cuda.empty_cache()
    m=load();d=data('validation')
    b,n=1,8192
    report(phase='audit',step=0,of=6)
    names=['off','auto','rank','mean','pair','pair25']
    paths={}
    for name in names:
        if name in ['off','auto']:paths[name]=candidate(m,b,n,name)
        else:
            a=Diagonal(m,b,n,name[:4],.25 if name.endswith('25') else .125)
            a.capture();sync();paths[name]=a
    rng=random.Random(78)
    for j in range(6):
        xx,s=prompts(d,b,n,33000*j+10400)
        x=xx[:,:n].cuda();y=xx[:,n:].cuda()
        ref=teacher(m,x,y)
        ids,c,logs=native(m,x,keep=True)
        record('reference',j=j,starts=s,ids=ids.tolist(),**score(ref,ref,y))
        rng.shuffle(names)
        for name in names:
            a=paths[name]
            z=assess(a,x,y);sc=score(z,ref,y)
            q=timed(a,x);q['ticks']=a.ticks;q['pack_ms']=a.prepared.elapsed_time(pref)
            bad=int((torch.tensor(q['ids'])!=ids).sum())
            print(j,name,round(q['ms'],2),a.ticks,'gen_bad',bad,'teacher_bad',32-sum(sc['agree']),'kl',round(sc['kl'],4),'logitdiff',sc['diff'])
            record('eval',j=j,mode=name,bad=bad,**q,**sc)
            if name=='off':print('audit',a.audit(ids,c,logs))
        del c,logs
        report(step=j+1,m={'request_ms':q['ms']})
run()
