#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TZ=Asia/Shanghai MPLBACKEND=Agg
export TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/torch" PYTHONHASHSEED=0
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" logs data
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "$@"
