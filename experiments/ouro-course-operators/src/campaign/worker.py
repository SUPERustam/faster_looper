import os,fcntl,subprocess,time,json,traceback,signal,importlib,math
from pathlib import Path
from ledger import DIR,OLD,REV,DS,BASE,read,write,digest,preflight,event
import orx_run as tracker

def smi(kind,fields):
    out=subprocess.check_output(['nvidia-smi','--query-'+kind+'='+fields,'--format=csv,noheader,nounits'],text=True)
    return [[x.strip() for x in l.split(',')] for l in out.splitlines() if l.strip()]
def lock(key,shared=False):
    f=open('/tmp/ouro-nla-'+key+'.lock','a')
    fcntl.flock(f,(fcntl.LOCK_SH if shared else fcntl.LOCK_EX)|fcntl.LOCK_NB)
    return f
def gpu(isolate,preferred=None):
    for attempt in range(600):
        try:host=lock('host',not isolate)
        except BlockingIOError:
            time.sleep(2);continue
        for i,u,name,mem in smi('gpu','index,uuid,name,memory.used'):
            if preferred is not None and int(i)!=preferred:continue
            if 'H100' not in name or int(mem)>64:continue
            try:g=lock(u)
            except BlockingIOError:continue
            apps=smi('compute-apps','gpu_uuid,pid')
            if any(isolate or a[0]==u for a in apps):
                g.close();continue
            os.environ['CUDA_VISIBLE_DEVICES']=u
            print('physical GPU',i,u,name,'isolation',isolate,'other apps',apps)
            return host,g,dict(index=i,uuid=u,name=name,others=apps)
        host.close()
        time.sleep(2)
    raise RuntimeError('No unoccupied GPU')

def main():
    job=read(Path('campaign/job.json'))
    cfg=job['config']
    assert cfg['model']==REV and cfg['dataset']==DS and job['control'] and job['saving']
    key=digest(cfg)
    rid=os.environ['ORX_RUN_ID']
    out=DIR/'jobs'/rid
    out.mkdir(parents=True,exist_ok=False)
    assert Path.cwd().is_relative_to('/home/rkhamatyarov')
    assert read(DIR/'reservations'/key)==job
    state=dict(job,run=rid,commit=os.environ['ORX_COMMIT'],experiment=os.environ['ORX_EXPERIMENT'],
               key=key,base=BASE,pilot=str(OLD),output=str(out),started=time.time())
    print('CONFIG',state)
    claim=lock(key)
    record=DIR/'claims'/key
    if record.exists() and read(record)['status']=='failed':
        prev=read(record)
        state.update(retry_of=prev['run'],retry_reason=prev['error'].strip().splitlines()[-1],repair='Retry an incomplete measurement after fixing the reported harness fault. No successful score discarded.')
    if record.exists() and read(record)['status'] in ('claimed','active','complete'):
        raise RuntimeError('Already claimed')
    def mark(status):
        state.update(status=status,updated=time.time())
        event(state)
        write(out/'state.json',state)
        write(record,state)
    def stop(*args):
        raise InterruptedError('terminated')
    signal.signal(signal.SIGTERM,stop)
    run=tracker.progress(1,unit='checks',phase='setup',interval=0)
    mark('claimed')
    try:
        manifest=preflight()
        host,card,state['gpu']=gpu(job.get('isolate',False),job.get('card'))
        mark('active')
        import torch, transformers, scipy, triton, numpy
        from fast_ouro import load_model
        assert torch.cuda.device_count()==1
        torch.manual_seed(cfg.get('seed',20261215))
        torch.backends.cuda.matmul.allow_tf32=False
        prop=torch.cuda.get_device_properties(0)
        assert str(prop.uuid).lower()==state['gpu']['uuid'][4:].lower()
        state['versions']={p.__name__:str(p.__version__) for p in (torch,transformers,scipy,triton,numpy)}
        print('versions',state['versions'],'device',prop)
        model,tok=load_model(Path('/tmp/Ouro-1.4B'),'cuda',torch.bfloat16)
        # JH exposes the host PID to NVML and a different PID inside Jupyter.
        # Resolve the process after the CUDA context starts on the empty, locked UUID.
        procs=smi('compute-apps','gpu_uuid,pid')
        own=[p for u,p in procs if u==state['gpu']['uuid']]
        assert len(own)==1 and (not job.get('isolate') or len(procs)==1),procs
        state['nvml_pid']=os.environ['OUR_NVML_PID']=own[0]
        print('physical GPU PID',own[0],'namespace PID',os.getpid())
        module=importlib.import_module(job['module'])
        run.step(1)
        run.phase('evaluate',job.get('units',1),'checks')
        with torch.inference_mode():
            result=module.evaluate(model,tok,job,out,run)
        torch.cuda.synchronize()
        state['end_apps']=smi('compute-apps','gpu_uuid,pid')
        state['peak_mib']=torch.cuda.max_memory_allocated()/2**20
        print('end apps',state['end_apps'])
        if job.get('isolate'):
            assert state['end_apps']==[[state['gpu']['uuid'],state['nvml_pid']]]
        result['metrics']={k:float(v) for k,v in result['metrics'].items() if isinstance(v,(float,int)) and math.isfinite(v)}
        if not result['metrics']:raise ValueError('Missing measurement')
        write(out/'result.json',result)
        run.step(job.get('units',1),**result['metrics'],finished=1)
        print('RESULT',json.dumps(result,allow_nan=False))
        state['metrics']=result['metrics']
        mark('complete')
    except BaseException:
        state['error']=traceback.format_exc()[-2000:]
        mark('failed')
        raise
if __name__=='__main__':main()
