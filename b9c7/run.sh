set -eu
cd b9c7
export PATH=/opt/conda/bin:$PATH CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2
export HF_HOME=/tmp/b9c7/hf HF_HUB_OFFLINE=1 PYTHONPATH=/tmp/b9c7/deps PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/tmp/b9c7/cobalt31b-triton
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT=$BASE/cobalt31b-live-lookahead-$ORX_RUN_ID
mkdir "$OUT"
if nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader | grep -Eq '^[0-9]'; then
    echo 'GPU 3 still occupied' >&2
    exit 1
fi
/usr/local/cuda/bin/nvcc -O3 -arch=sm_90 --shared -Xcompiler -fPIC norm.cu fourrow.cu merge.cu -o "/tmp/b9c7/${OUT##*/}.so"
exec python -u live_lookahead.py
