#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HOME=/tmp/ouro-advanced-nla/cache HF_MODULES_CACHE=/tmp/ouro-adv-modules-$ORX_RUN_ID
export CUDA_CACHE_PATH=/tmp/ouro-advanced-nla/cuda-cache MPLCONFIGDIR=/tmp/ouro-adv-mpl XDG_CACHE_HOME=/tmp/ouro-advanced-nla/cache
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
if [[ -f course_nla/plan.json ]]; then
    export PYTHONPATH="$PWD/course_nla:$PWD/campaign:$PYTHONPATH"
    export TRITON_CACHE_DIR=/tmp/ouro-course-nla/triton CUDA_CACHE_PATH=/tmp/ouro-course-nla/cuda
    export HF_HOME=/tmp/ouro-course-nla/cache XDG_CACHE_HOME=/tmp/ouro-course-nla/cache
    job="/opt/search-photo/rkhamatyarov/ouro-course-nla/jobs/$ORX_RUN_ID"
    mkdir -p "$(dirname "$job")"
    mkdir "$job"
    /opt/search-photo/rkhamatyarov/venvs/benchmark-venv/bin/python -u course_nla/start.py 2>&1 | tee "$job/console.log"
    exit
fi
exec /opt/search-photo/rkhamatyarov/venvs/benchmark-venv/bin/python -u campaign/worker.py
