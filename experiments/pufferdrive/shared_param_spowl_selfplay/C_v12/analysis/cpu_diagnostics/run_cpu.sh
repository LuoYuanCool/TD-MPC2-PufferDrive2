#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD" MPLBACKEND=Agg
exec nice -n 15 /home/liangshuang/tdmpc2/.venv/bin/python -B -u run_cpu.py "$@"
