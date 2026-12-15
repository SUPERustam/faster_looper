"""Run one experiment on its own H100. All paths refer to pinned, local inputs."""
import os, sys, importlib, time, json, math, hashlib, traceback, signal
from pathlib import Path
from ledger import read, write, digest, preflight, REV, DS
from worker import gpu, smi, lock

ROOT = Path('/opt/search-photo/rkhamatyarov/ouro-course-nla')
def report(phase, step, total, **metrics):
    assert all(type(v) in (float,int) and math.isfinite(v) for v in metrics.values())
    print('::orx:: '+json.dumps(dict(phase=phase,step=step,of=total,unit='checks',m=metrics)),flush=True)

def main():
    job=read(Path('course_nla/plan.json'))
    rid=os.environ['ORX_RUN_ID']
    out=ROOT/'jobs'/rid
    assert Path.cwd().is_relative_to('/home/rkhamatyarov')
    assert job['model']==REV and job['dataset']==DS and job['control'] and job['falsify']
    state=dict(run=rid,commit=os.environ['ORX_COMMIT'],experiment=os.environ['ORX_EXPERIMENT'],
               job=job,key=digest(job),started=time.time(),output=str(out),status='setup')
    write(out/'state.json',state)
    print('CONFIG',json.dumps(state))
    report('setup',0,4,checks=0)
    def stop(*args):
        raise InterruptedError('terminated')
    signal.signal(signal.SIGTERM,stop)
    try:
        claim=lock(state['key'])
        preflight()
        report('setup',1,4,checks=0)
        isolated=job.get('isolate',False)
        host,card,state['gpu']=gpu(isolated,job.get('card'))
        import torch, transformers, scipy, triton, numpy
        from fast_ouro import load_model
        assert torch.cuda.device_count()==1
        torch.manual_seed(job['seed'])
        torch.backends.cuda.matmul.allow_tf32=False
        prop=torch.cuda.get_device_properties(0)
        assert str(prop.uuid).lower()==state['gpu']['uuid'][4:].lower()
        state['versions']={p.__name__:str(p.__version__) for p in (torch,transformers,scipy,triton,numpy)}
        print('VERSIONS',state['versions'],prop)
        report('setup',2,4,checks=0)
        model,tok=load_model(Path('/tmp/Ouro-1.4B'),'cuda',torch.bfloat16)
        apps=smi('compute-apps','gpu_uuid,pid')
        own=[p for u,p in apps if u==state['gpu']['uuid']]
        assert len(own)==1 and (not isolated or len(apps)==1),apps
        state['nvml_pid']=os.environ['OUR_NVML_PID']=own[0]
        report('setup',3,4,checks=0)
        module=importlib.import_module(job['module'])
        state.update(status='active',ready=time.time())
        write(out/'state.json',state)
        report('setup',4,4,checks=0)
        unit=job['units']
        n=0
        def step(**metrics):
            nonlocal n
            n+=1
            assert n<=unit
            report('evaluate',n,unit,checks=n,**metrics)
        report('evaluate',0,unit,checks=0)
        with torch.inference_mode():
            result=module.evaluate(model,tok,job,out,step)
        torch.cuda.synchronize()
        state['end_apps']=smi('compute-apps','gpu_uuid,pid')
        state['peak_mib']=torch.cuda.max_memory_allocated()/2**20
        if isolated:
            assert state['end_apps']==[[state['gpu']['uuid'],state['nvml_pid']]]
        assert n==unit-1,(n,unit)
        step(**result['metrics'])
        write(out/'result.json',result)
        print('RESULT',json.dumps(result['metrics'],allow_nan=False))
        state.update(status='complete',result_sha=hashlib.sha256((out/'result.json').read_bytes()).hexdigest())
    except BaseException:
        state.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        state.update(ended=time.time())
        write(out/'state.json',state)
        print('FINISH',state['status'],state['ended']-state['started'],state.get('peak_mib'))
if __name__=='__main__':
    main()
