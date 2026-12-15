set -euo pipefail
cd b9c7
export PATH=/opt/conda/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/tmp/b9c7/hf PYTHONPATH=/tmp/b9c7/deps
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT="$BASE/$(cat round)-${ORX_RUN_ID:?}"
export TRITON_CACHE_DIR="/tmp/b9c7/${OUT##*/}/triton" CUDA_CACHE_PATH="/tmp/b9c7/${OUT##*/}/cuda"
mkdir "$OUT"
exec > >(tee "$OUT/log") 2>&1
echo '::orx:: {"phase":"setup","step":0,"of":1}'
nvidia-smi --id=3 --query-gpu=index,name,memory.free,utilization.gpu --format=csv
sha256sum *.py norm.cu round run.sh
cp *.py norm.cu round run.sh "$OUT/"
echo "EVIDENCE $OUT"
/usr/local/cuda/bin/nvcc -O3 -arch=sm_90 --shared -Xcompiler -fPIC norm.cu -o "/tmp/b9c7/${OUT##*/}.so"
python -u prism_restarted_draft.py
