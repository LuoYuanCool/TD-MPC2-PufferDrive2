#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_THREAD_LIMIT=2 MPLBACKEND=Agg
export TMPDIR="$root/build/cache" TORCHINDUCTOR_CACHE_DIR="$root/build/cache" TRITON_CACHE_DIR="$root/build/cache" XDG_CACHE_HOME="$root/build/cache" MPLCONFIGDIR="$root/build/cache/mpl"
mkdir -p "$TMPDIR"
export PYTHONPATH="$root:$root/..:${PYTHONPATH:-}"
exec nice -n 12 /home/liangshuang/tdmpc2/.venv/bin/python -B -u "$@"
