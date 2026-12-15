set -euo pipefail
export CUDA_VISIBLE_DEVICES=3 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT=$BASE/cobalt01-byte-planes-$ORX_RUN_ID
mkdir "$OUT"
exec /opt/conda/bin/python -u b9c7/byte_planes.py
