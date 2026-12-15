set -eu
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2 TRITON_CACHE_DIR=/tmp/b9c7/cobalt05-triton
export OUT=/opt/search-photo/rkhamatyarov/ouro-b9c7/cobalt05-qk-$ORX_RUN_ID
mkdir "$OUT"
exec /opt/conda/bin/python -u b9c7/qk_codec.py
