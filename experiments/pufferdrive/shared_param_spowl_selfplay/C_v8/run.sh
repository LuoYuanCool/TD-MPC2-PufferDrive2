#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TZ=Asia/Shanghai
cache=/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/C_v8/cache
export TMPDIR="$cache/tmp" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" MPLCONFIGDIR="$cache/matplotlib"
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "${@:-pipeline.py}"
