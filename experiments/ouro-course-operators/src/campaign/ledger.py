"""Append-only campaign registry, with immutable historical evidence referenced by digest."""
from pathlib import Path
import json, hashlib, os, fcntl, time

DIR = Path('/opt/search-photo/rkhamatyarov/ouro-advanced-nla')
PRIOR = DIR.parent / 'ouro-anchored-low-rank'
OLD = PRIOR / 'runs/pilot-20261213T111218Z-1T9i'
HISTORY = PRIOR / 'nla-20261214'
DATA = Path('/tmp/ouro-anchored-low-rank/data')
REV = '574fa66cb8bf5abdc979642d01cf2b79b16bfab1'
DS = 'b08601e04326c79dfdd32d625aee71d232d685c3'
BASE = 'f2e1c3dc66b68dfcb924d7417e7110484bde9d648af48a728b1ebbb1eea94942'
CASES = [[1,512],[1,8192],[4,512]]

def read(p):
    return json.loads(p.read_text())

def digest(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def write(p,x):
    tmp = p.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)

def event(state):
    with (DIR / 'ledger.jsonl').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        if state['status']=='claimed':
            for line in f:
                r=json.loads(line)
                if r.get('key')==state['key'] and r['status'] in ('claimed','active','complete'):
                    last=r
                elif r.get('key')==state['key']:
                    last=None
            if locals().get('last'):
                raise RuntimeError('Duplicate configuration '+last['run'])
        f.seek(0,2)
        f.write(json.dumps(state,allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())

def preflight():
    manifest=read(DIR/'preflight.json')
    assert (manifest['published'],manifest['model'],manifest['dataset'])==(BASE,REV,DS)
    for name,value in manifest['baseline'].items():
        assert hashlib.sha256((Path('campaign/fast_ouro')/name).read_bytes()).hexdigest()==value
    for p,item in manifest['files'].items():
        assert Path(p).stat().st_size==item['bytes'],p
        if p.endswith('.parquet'):
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==item['digest']
    return manifest
