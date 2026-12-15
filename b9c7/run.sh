set -eu
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2 TRITON_CACHE_DIR=/tmp/b9c7/cobalt07-triton
export PYTHONPATH=/tmp/b9c7/deps
export OUT=/opt/search-photo/rkhamatyarov/ouro-b9c7/cobalt07-attn-$ORX_RUN_ID
mkdir "$OUT"
exec /opt/conda/bin/python -u b9c7/native_replay.py
