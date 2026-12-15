set -eu
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2
export OUT=/opt/search-photo/rkhamatyarov/ouro-b9c7/cobalt03-plane-dict-$ORX_RUN_ID
mkdir "$OUT"
exec /opt/conda/bin/python -u b9c7/plane_dict.py
