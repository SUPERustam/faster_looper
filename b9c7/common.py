import os,time,sys,json,statistics,random,subprocess,re,math
from pathlib import Path
import torch,transformers,pyarrow.parquet as pq,numpy as np
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
base=Path(os.environ['BASE'])
out=Path(os.environ['OUT'])
modeldir='/tmp/Ouro-1.4B'
work=[(1,512),(1,8192),(4,512)]
clock=time.perf_counter
sync=torch.cuda.synchronize
def report(**kw):print('::orx:: '+json.dumps(kw),flush=True)
def record(name,/,**kw):
    with open(out/(name+'.jsonl'),'a') as f:f.write(json.dumps(kw)+'\n')
def load():
    global tok
    t=clock()
    tok=AutoTokenizer.from_pretrained(modeldir,trust_remote_code=True)
    m=AutoModelForCausalLM.from_pretrained(modeldir,trust_remote_code=True,dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map={'':0}).eval().cuda()
    m.early_exit_threshold=m.config.early_exit_threshold=None
    m.early_exit_step=3
    assert m.model.total_ut_steps==4 and len(m.model.layers)==24 and m.lm_head.weight.dtype==torch.bfloat16
    sync()
    info=dict(model=type(m).__name__,rev='574fa66cb8bf5abdc979642d01cf2b79b16bfab1',data='b08601e04326c79dfdd32d625aee71d232d685c3',device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,python=sys.version,attn=m.config._attn_implementation,passes=4,exit_at_step=3,threshold=None,weighted=False,precision=str(m.dtype),cold_load_s=clock()-t)
    print(info);record('settings',**info)
    return m
def data(split):
    rows=pq.read_table('/tmp/ouro-anchored-low-rank/data/'+split+'-00000-of-00001.parquet',columns=['text'])['text'].to_pylist()
    articles=[]
    for row in rows:
        s=row.strip()
        if s.startswith('= ') and not s.startswith('= =') and s.endswith(' ='):articles.append([])
        if articles:articles[-1].append(row)
    assert len(articles)>10
    ids=tok(['\n'.join(a)+'\n' for a in articles],add_special_tokens=False,verbose=False)['input_ids']
    ends=np.cumsum([len(x) for x in ids])
    return torch.tensor([v for a in ids for v in a],dtype=torch.long),ends
def prompts(d,b,n,offset):
    ids,ends=d
    starts=[(offset+i*(len(ids)//b))%(len(ids)-n-33) for i in range(b)]
    return torch.stack([ids[s:s+n+32] for s in starts]),starts
def fwd(m,x,c=None,k=1):
    return m(input_ids=x,past_key_values=c,use_cache=True,logits_to_keep=k,exit_at_step=3,use_weighted_exit=False)
def native(m,x,steps=32,keep=False):
    c=None;seq=[];logs=[]
    for i in range(steps):
        z=fwd(m,x,c);c=z.past_key_values
        x=z.logits[:,-1].argmax(-1,keepdim=True);seq.append(x)
        if keep: logs.append(z.logits[:,-1])
        if i==0:pref.record()
    return torch.cat(seq,1).cpu(),c,logs
pref=torch.cuda.Event(enable_timing=True)
def timed(func,x):
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    sync();torch.cuda.reset_peak_memory_stats()
    t=clock();a.record()
    ids,c,l=func(x)
    b.record();sync();ms=1000*(clock()-t)
    return dict(ms=ms,pref_ms=a.elapsed_time(pref),decode_ms=pref.elapsed_time(b)/31,peak_GB=torch.cuda.max_memory_allocated()/1e9,ids=ids.tolist())
