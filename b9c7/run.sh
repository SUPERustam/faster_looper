set -euo pipefail
cd b9c7
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT="$BASE/$(cat round)-${ORX_RUN_ID:?}"
mkdir "$OUT"
exec > >(tee "$OUT/log") 2>&1
echo '::orx:: {"phase":"setup"}'
nvidia-smi --id=2 --query-gpu=index,name,memory.free,utilization.gpu --format=csv
sha256sum prism_sparse.py round run.sh
cp prism_sparse.py round run.sh "$OUT/"
echo "EVIDENCE $OUT"
/opt/conda/bin/python -u prism_sparse.py
