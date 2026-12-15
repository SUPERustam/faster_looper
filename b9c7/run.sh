set -euo pipefail
cd b9c7
export PATH=/opt/conda/bin:$PATH
export HF_HOME=/tmp/b9c7/hf PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/b9c7/deps HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR=/tmp/b9c7/triton CUDA_CACHE_PATH=/tmp/b9c7/cuda OMP_NUM_THREADS=3 PIP_CACHE_DIR=/tmp/b9c7/pip
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT=$BASE/$(cat round)
mkdir -p "$OUT"
exec > >(tee -a "$OUT/log") 2>&1
echo '::orx:: {"phase":"setup"}'
date -u
hostname
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu,driver_version --format=csv
sha256sum *.py round run.sh
cp *.py round run.sh "$OUT/"
if [ ! -d "$PYTHONPATH/transformers" ]; then
 python -m pip install -q --target "$PYTHONPATH" --no-deps transformers==4.56.2 tokenizers==0.22.1 huggingface-hub==0.35.3 safetensors==0.6.2 regex==2025.9.18
fi
cp *.cu "$OUT/"
time /usr/local/cuda/bin/nvcc -O3 -arch=sm_90 --shared -Xcompiler -fPIC norm.cu -o /tmp/b9c7/$(cat round).so
echo '::orx:: {"phase":"trace"}'
pids=()
for j in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$j python -u main.py "$j" & pids+=("$!"); done
waitall=0
for p in "${pids[@]}"; do wait "$p" || waitall=1; done
exit "$waitall"
