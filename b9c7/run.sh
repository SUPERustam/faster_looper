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
    sha256sum quartz_shared_tiles.py quartz_live_pages.py quartz_page_split.py quartz_sibling_pages.py round run.sh
    cp quartz_shared_tiles.py quartz_live_pages.py quartz_page_split.py quartz_sibling_pages.py round run.sh "$OUT/"
    echo '::orx:: {"step":1,"of":1}'
    python -u quartz_shared_tiles.py
} 2>&1 | tee "$OUT/log"
