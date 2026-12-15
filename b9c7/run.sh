set -euo pipefail
cd b9c7
export PATH=/opt/conda/bin:$PATH
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export BASE=/opt/search-photo/rkhamatyarov/ouro-b9c7
export OUT=$BASE/$(cat round)
mkdir "$OUT"
{
    echo '::orx:: {"phase":"setup","step":0,"of":1}'
    sha256sum quartz_screen.py quartz_pairing.py round run.sh
    cp quartz_screen.py quartz_pairing.py round run.sh "$OUT/"
    echo '::orx:: {"step":1,"of":1}'
    python -u quartz_pairing.py
} 2>&1 | tee "$OUT/log"
