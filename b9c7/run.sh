set -euo pipefail
cd b9c7
export PATH=/opt/conda/bin:$PATH
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT=$BASE/$(cat round)
mkdir "$OUT"
exec > >(tee "$OUT/log") 2>&1
echo '::orx:: {"phase":"setup"}'
sha256sum quartz_jacobian.py round run.sh
cp quartz_jacobian.py round run.sh "$OUT/"
python -u quartz_jacobian.py
