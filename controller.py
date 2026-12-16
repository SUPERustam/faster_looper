"""Submit the committed Python sources as a private Kaggle script and collect results."""
import csv
import json
from pathlib import Path
import tempfile
import time
import uuid

try:
    import orx_run as orx
except Exception:
    from contextlib import nullcontext
    class Silent:
        def progress(self): return nullcontext(self)
        def phase(self, *args, **kwargs): return nullcontext(self)
        def row(self, *args, **kwargs): pass
        def step(self, *args, **kwargs): pass
    orx = Silent()


def package(folder, kernel):
    sources = {name: Path(name).read_text() for name in
               ('check.py','data.py','ouro.py','projection.py','pilot.py','study.py','charts.py','orx_figstyle.py')}
    code = f"""import sys, subprocess, runpy, tempfile
from pathlib import Path
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.57.3'])
with tempfile.TemporaryDirectory() as source:
    for name, body in {sources!r}.items():
        (Path(source)/name).write_text(body)
    sys.path.insert(0,source)
    runpy.run_module('study',run_name='__main__')
"""
    (folder/'run.py').write_text(code)
    (folder/'kernel-metadata.json').write_text(json.dumps(dict(
        id=kernel, title=kernel.split('/')[-1].replace('-', ' ').title(),
        code_file='run.py', language='python', kernel_type='script',
        is_private=True, enable_gpu=True, enable_internet=True,
        dataset_sources=[], competition_sources=[], kernel_sources=[])))


def main():
    from kaggle import api
    slug = 'ouro-decode-' + uuid.uuid4().hex[:10]
    kernel = api.config_values['username'] + '/' + slug
    with orx.progress() as run:
        with run.phase('submit'), tempfile.TemporaryDirectory() as tmp:
            package(Path(tmp), kernel)
            response = api.kernels_push(tmp)
            if not response or response.error:
                raise RuntimeError(getattr(response, 'error', 'Submission failed'))
            print('https://www.kaggle.com/code/' + kernel, flush=True)
        with run.phase('kaggle'):
            while True:
                time.sleep(30)
                status = api.kernels_status(kernel)
                print(status.status.name, flush=True)
                if status.status.name == 'COMPLETE':
                    break
                if status.status.name not in ('QUEUED', 'RUNNING', 'NEW_SCRIPT'):
                    raise RuntimeError(status.failure_message or status.status.name)
        with run.phase('collect', total=1, unit='bundle') as phase:
            out = Path.home()/'.local/share/openresearch/files/faster-looper/ouro-anchored-updates/runs'/slug
            out.mkdir(parents=True)
            api.kernels_output(kernel, path=str(out))
            print('Evidence', out)
            with (out/'timing.csv').open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                print(json.dumps(row))
                phase.row('timing', case=f"{row['arm']} {row['context']} × {row['batch']}",
                          median_ms=float(row['median_ms_per_step']), p95_ms=float(row['p95_ms_per_step']))
            phase.step(1, median_ms=float(rows[0]['median_ms_per_step']))


if __name__ == '__main__':
    main()
