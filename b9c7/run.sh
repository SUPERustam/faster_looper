set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OUT=/opt/search-photo/rkhamatyarov/ouro-b9c7/cobalt21-copy-$ORX_RUN_ID
mkdir "$OUT"
exec /opt/conda/bin/python -u b9c7/copy_proposals.py
