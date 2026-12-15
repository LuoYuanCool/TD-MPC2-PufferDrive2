#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TZ=Asia/Shanghai
cache=/tmp/liangshuang_cv10_cache
mkdir -p "$cache"/{tmp,inductor,triton,matplotlib}
export TMPDIR="$cache/tmp" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" MPLCONFIGDIR="$cache/matplotlib"
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "${@:-pipeline.py}"
