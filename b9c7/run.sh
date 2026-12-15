set -eu
cd b9c7
export PATH=/opt/conda/bin:$PATH CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2
export HF_HOME=/tmp/b9c7/hf HF_HUB_OFFLINE=1 PYTHONPATH=/tmp/b9c7/deps PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/tmp/b9c7/cobalt31-triton
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT=$BASE/cobalt31-live-lookahead-$ORX_RUN_ID
mkdir "$OUT"
# Serialize GPU use with the preceding fused graph screen, if still active.
python - <<'PYWAIT'
import os
import select
from pathlib import Path
pid = 2843733
try:
    fd = os.pidfd_open(pid)
except ProcessLookupError:
    fd = None
if fd is not None:
    try:
        try:
            same_job = b'ORX_RUN_ID=a21f13d0-7cf7-45d1-918e-d202b3ad4e23' in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
        except FileNotFoundError:
            same_job = False
        if same_job:
            select.select([fd], [], [])
    finally:
        os.close(fd)
PYWAIT
if nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader | grep -Eq '^[0-9]'; then
    echo 'GPU 3 still occupied' >&2
    exit 1
fi
/usr/local/cuda/bin/nvcc -O3 -arch=sm_90 --shared -Xcompiler -fPIC norm.cu fourrow.cu merge.cu -o "/tmp/b9c7/${OUT##*/}.so"
exec python -u live_lookahead.py
