#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Shanghai MPLBACKEND=Agg
export TMPDIR="$PWD/build/cpu" XDG_CACHE_HOME="$PWD/build/cpu" MPLCONFIGDIR="$PWD/build/cpu/mpl" TORCHINDUCTOR_CACHE_DIR="$PWD/build/cpu/inductor"
export PYTHONPATH="$PWD/../../../../tdmpc2:$PWD/..:$PWD/../C_v12/analysis/cpu_diagnostics:$PWD/../C_v12/analysis/cpu_m123"
mkdir -p "$TMPDIR"
exec nice -n 15 /home/liangshuang/tdmpc2/.venv/bin/python -B -u "$@"
