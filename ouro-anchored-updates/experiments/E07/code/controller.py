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
        def progress(self, **kwargs): return nullcontext(self)
        def phase(self, *args, **kwargs): return nullcontext(self)
        def row(self, *args, **kwargs): pass
        def step(self, *args, **kwargs): pass
    orx = Silent()


def package(folder, kernel):
    sources = {name: Path(name).read_text() for name in
               ('check.py','data.py','ouro.py','projection.py','pilot.py','study.py','charts.py','orx_figstyle.py')}
    code = f"""import sys, subprocess, runpy, tempfile
from pathlib import Path
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.56.2'])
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


def submit_when_available(api, folder, attempts=120):
    """Let Kaggle enforce the account's batch-GPU concurrency limit."""
    for attempt in range(attempts):
        response = api.kernels_push(folder)
        if response and not response.error:
            return
        reason = getattr(response, 'error', 'Submission failed') or 'Submission failed'
        if 'Maximum batch GPU session count' not in reason:
            raise RuntimeError(reason)
        if attempt + 1 < attempts:
            print('Waiting for an available Kaggle GPU notebook slot', flush=True)
            time.sleep(60)
    raise TimeoutError('Kaggle GPU notebook capacity did not free within two hours')


def main():
    from kaggle import api
    slug = 'ouro-decode-' + uuid.uuid4().hex[:10]
    kernel = api.config_values['username'] + '/' + slug
    with orx.progress(phase='submit', total=1, unit='script') as run:
        with tempfile.TemporaryDirectory() as tmp:
            package(Path(tmp), kernel)
            submit_when_available(api, tmp)
            print('https://www.kaggle.com/code/' + kernel, flush=True)
        run.step(1)
        with run.phase('kaggle', total=7, unit='paired rounds') as progress:
            done = 0
            while True:
                time.sleep(30)
                status = api.kernels_status(kernel)
                print(status.status.name, flush=True)
                try:
                    lines = json.loads(api.kernels_logs(kernel) or '[]')
                    for line in lines:
                        msg = line['data'].strip()
                        if msg.startswith('REPLAY ') and int(msg[7:]) > done:
                            done = int(msg[7:])
                            progress.step(done)
                    if status.status.name == 'ERROR':
                        print(''.join(line['data'] for line in lines[-35:]), flush=True)
                except Exception as exc:
                    print('Log unavailable:', type(exc).__name__, flush=True)
                if status.status.name == 'COMPLETE':
                    progress.step(7)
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
                phase.row('timing', case=f"{row['arm']} rank {row['rank']}",
                          median_ms=float(row['median_ms_per_step']), p95_ms=float(row['p95_ms_per_step']))
            phase.step(1, median_ms=float(rows[0]['median_ms_per_step']))


if __name__ == '__main__':
    main()
