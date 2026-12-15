set -euo pipefail
cd b9c7
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/tmp/b9c7/hf PYTHONPATH=/tmp/b9c7/deps
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT="$BASE/$(cat round)-${ORX_RUN_ID:?}"
mkdir "$OUT"
exec > >(tee "$OUT/log") 2>&1
echo '::orx:: {"phase":"setup","step":0,"of":1}'
nvidia-smi --id=2 --query-gpu=index,name,memory.free,utilization.gpu --format=csv
sha256sum prism_prefill_query.py common.py round run.sh
cp prism_prefill_query.py common.py round run.sh "$OUT/"
echo "EVIDENCE $OUT"
/opt/conda/bin/python -u prism_prefill_query.py
