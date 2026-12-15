set -euo pipefail
cd b9c7
export PATH=/opt/conda/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT=$BASE/$(cat round)
mkdir "$OUT"
exec > >(tee "$OUT/log") 2>&1
echo '::orx:: {"phase":"setup"}'
nvidia-smi --id=1 --query-gpu=index,name,memory.free,driver_version --format=csv
sha256sum quartz_screen.py round run.sh
cp quartz_screen.py round run.sh "$OUT/"
python -u quartz_screen.py
