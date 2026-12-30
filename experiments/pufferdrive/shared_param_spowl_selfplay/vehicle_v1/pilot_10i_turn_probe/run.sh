#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TZ=Asia/Shanghai MPLBACKEND=Agg
export TMPDIR="$PWD/cache/$1" PYTHONHASHSEED=0
export XDG_CACHE_HOME="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torch"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u probe.py "$@"
