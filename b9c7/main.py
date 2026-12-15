from bench import *
from joint import Joint
@torch.inference_mode()
def run():
    torch.manual_seed(329)
    status('cold');m=load();d=data('validation')
    b,n=1,8192
    modes=['native','off','auto','control','local_pair_bound','joint80p4','duplicatejoint80p4','joint96p0','joint0p24','joint48p0']
    for it,start in enumerate([40203,172945]):
        x,labels=select(d,[start],n)
        ref=native(m,x,keep=True)
        t=teacher(m,x,labels)
        report(phase='screen'+str(it),step=0,of=len(modes))
        for k,mode in enumerate(modes if not it else modes[::-1]):
            housekeeping();startclock=clock()
            a=build_one(m,b,n,mode)
            sync();setup=clock()-startclock
            z=a(x)
            isjoint=isinstance(a,Joint)
            detail=dict(breakdown=a.breakdown(x),relative=a.check(),exact=a.used,width=a.wide) if isjoint else {}
            if isjoint:assert detail['relative']<.04,detail
            cold=measure(a,x,mode)
            ts=[measure(a,x,mode) for _ in range(3)]
            ids=ts[0]['ids'];assert all(row['ids']==ids for row in ts)
            bad=int((ref[0]!=torch.tensor(ids)).sum())
            y=t if mode=='native' else assess(a,x,labels)
            sc=score(y,t,labels);mean=statistics.mean(r['ms'] for r in ts)
            record('pilot',it=it,mode=mode,n=n,b=b,start=start,setup=setup,cold=cold,times=ts,mean_ms=mean,bad=bad,**sc,**detail)
            print(it,mode,round(mean,3),round(ts[0].get('pack_ms',0),2),bad,sum(sc['agree']),round(sc['kl'],6),detail,flush=True)
            del a,z,y
            report(step=k+1,m={'request_ms':mean})
        del ref,t
    status('end')
run()
