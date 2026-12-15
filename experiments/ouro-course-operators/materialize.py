#!/usr/bin/env python3
"""Verify or reconstruct an experiment directory without invoking a launcher.

The exported source is immutable. Each snapshot uses its own exact module list
so old definitions cannot leak into later trials and vice versa.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re
import sys

ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def relative(name):
    q=Path(name)
    if q.is_absolute() or '..' in q.parts:
        raise ValueError(f'Unsafe path: {name}')
    return q


def files(code,index):
    spec=index['snapshots'][code]
    paths={p:'src/'+p for p in index['common']}
    for f in spec['course_files']:
        p='course_nla/'+f
        paths[p]=spec['overrides'].get(p,'src/'+p)
    assert set(spec['overrides'])<=set(paths)
    paths['course_nla/plan.json']=spec['plan']
    return paths


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O to retain validation checks')
    index=read('Source-index.json')
    registry=read('Registry.json')
    by_code={item['record'][0]:item for item in registry.values()}
    assert len(by_code)==len(registry)
    for p,want in index['paths'].items():
        data=(ROOT/relative(p)).read_bytes()
        assert sha(data)==want, p
        if p.endswith('.py'):
            ast.parse(data,filename=p)
        elif p.endswith('.json'):
            json.loads(data)
    for code,spec in index['snapshots'].items():
        assert re.fullmatch('[BRQT][0-9]+',code)
        export=files(code,index)
        assert all(p in index['paths'] for p in export.values())
        job=read(spec['plan'])
        assert 'course_nla/'+job['module']+'.py' in export
        if job.get('builder'):
            assert 'course_nla/'+job['builder']+'.py' in export
        if 'freeze_hash' in job:
            assert sha((ROOT/'Frozen.json').read_bytes())==job['freeze_hash']
            assert index['paths'][export['course_nla/Frozen.json']]==job['freeze_hash']
        if code in by_code:
            state=read('evidence/'+by_code[code]['run']+'/state.json')
            assert spec['commit']==state['commit'] and state['job']==job, code
    assert set(by_code)<=set(index['snapshots'])
    assert {s['plan'] for s in index['snapshots'].values()}=={p for p in index['paths'] if p.startswith('configs/')}
    print('Verified',len(index['paths']),'source and configuration digests for',
          len(index['snapshots']),'snapshots.',len(registry),'experiments have linked evidence.')
    return index


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code',nargs='?',help='Experiment code, e.g. T1. Omit for verification only.')
    parser.add_argument('destination',nargs='?',type=Path,help='A new directory to create.')
    args=parser.parse_args()
    idx=verify()
    if args.code is None and args.destination is None:
        return
    if args.code not in idx['snapshots'] or args.destination is None:
        parser.error('Supply one of '+', '.join(idx['snapshots'])+' and a new destination path')
    paths=files(args.code,idx)
    # Refuse to overwrite any file or merge with previous reconstructions.
    target=args.destination
    target.mkdir(exist_ok=False)
    for dest,name in sorted(paths.items()):
        p=target/relative(dest)
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:
            f.write((ROOT/relative(name)).read_bytes())
        assert sha(p.read_bytes())==idx['paths'][name]
    print('Prepared',len(paths),'files of',args.code,'at',target,'without launching a job.')


if __name__=='__main__':
    main()
