set -euo pipefail
cd b9c7
export PATH=/opt/conda/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export HF_HOME=/tmp/b9c7/hf PYTHONPATH=/tmp/b9c7/deps HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT=$BASE/$(cat round)
mkdir "$OUT"
{
    echo '::orx:: {"phase":"setup","step":0,"of":1}'
    nvidia-smi --id=1 --query-gpu=index,name,memory.free,driver_version --format=csv
    sha256sum quartz_affine_live.py quartz_affine.py quartz_greedy.py quartz_screen.py norm.cu round run.sh
    cp quartz_affine_live.py quartz_affine.py quartz_greedy.py quartz_screen.py norm.cu round run.sh "$OUT/"
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_90 --shared -Xcompiler -fPIC norm.cu -o "/tmp/b9c7/$(cat round).so"
    echo '::orx:: {"step":1,"of":1}'
    python -u quartz_affine_live.py
} 2>&1 | tee "$OUT/log"
