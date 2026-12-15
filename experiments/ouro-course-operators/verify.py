#!/usr/bin/env python3
"""Read-only verification, including an optional reconstruction in scratch space."""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
TABLES=('Ledger','Latency','Setup','Timing-audits','Validation-audits',
        'Quality','Stress','Ranking','Five-methods','Implementations','Ablation-work','Article-sensitivity','Panel-coverage','Controls')


def invoke(root,*args):
    subprocess.run([sys.executable,'-B',*args],cwd=root,check=True)


def integrity():
    count=0
    p=ROOT/'SHA256SUMS'
    if p.exists():
        for line in p.read_text().splitlines():
            want,name=line.split('  ',1)
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            h=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            if h!=want:
                raise ValueError(f'Checksum failed for {name}')
            count+=1
        print('Checked',count,'file hashes',flush=True)
    for name in ROOT.glob('*.py'):
        ast.parse(name.read_text(),filename=name.name)
    # The timed helper and original pilot must call the model identically.
    def native_ast(rel):
        m=ast.parse((ROOT/rel).read_bytes())
        defs=[d for d in m.body if isinstance(d,ast.FunctionDef) and d.name=='forward']
        assert len(defs)==1 and defs[0].args.defaults[-1].value==4
        return ast.dump(defs[0])
    assert native_ast('src/ouro.py')==native_ast('src/campaign/fast_ouro/model.py')
    invoke(ROOT,'materialize.py')
    r=json.loads((ROOT/'Registry.json').read_text())
    for item in r.values():
        d=ROOT/'evidence'/item['run']
        expected=json.loads((d/'state.json').read_text())
        assert expected['result_sha']==hashlib.sha256((d/'result.json').read_bytes()).hexdigest()
        assert expected['status']=='complete' and expected['run']==item['run']
    print('Checked',len(r),'result digests',flush=True)


def compare_csv(src,copy):
    """Allow floating-point reductions to differ in their last few bits."""
    with src.open(newline='') as a, copy.open(newline='') as b:
        for i,(l,r) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True)):
            if l==r:
                continue
            for j,(x,y) in enumerate(zip(l,r,strict=True)):
                if x==y:
                    continue
                try:
                    close = i>0 and math.isclose(float(x),float(y),rel_tol=2e-10,abs_tol=1e-10)
                except ValueError:
                    close = False
                if not close:
                    raise ValueError(f'{src.name}, row {i+1}, column {j+1}: {x!r} != {y!r}')


def rebuild():
    invoke(ROOT,'check_math.py')
    with tempfile.TemporaryDirectory(prefix='ouro-tables-') as name:
        d=Path(name)
        for f in ('generate_tables.py','analyze_final.py','Registry.json','Frozen.json'):
            shutil.copyfile(ROOT/f,d/f)
        shutil.copytree(ROOT/'evidence',d/'evidence')
        for script in ('generate_tables.py','analyze_final.py'):
            invoke(d,script)
        for t in TABLES:
            p=t+'.csv'
            compare_csv(ROOT/p,d/p)
        print('Reproduced',len(TABLES),'tables.',flush=True)
        # Re-render reports from the distributed copies of the tables that
        # just passed the numeric comparison. Avoid rounding drift across BLAS.
        for table in TABLES:
            shutil.copyfile(ROOT/(table+'.csv'),d/(table+'.csv'))
        shutil.copyfile(ROOT/'reports.py',d/'reports.py')
        invoke(d,'reports.py','.')
        for name in ('Results.md','Costs.md'):
            if (ROOT/name).read_bytes()!=(d/name).read_bytes():
                raise ValueError(f'The rebuilt report differs from {name}')
        print('Reproduced the results and costs reports. No published file was edited.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Recompute all reported tables with NumPy')
    args=parser.parse_args()
    integrity()
    if args.full:
        rebuild()
