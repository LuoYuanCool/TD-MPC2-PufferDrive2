#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export WORK="$1" ARM="P${1:1}" MODE=D
shift
case $WORK in P25A|P25B|T25A|T25B) ;; *) exit 23;; esac
d=$PWD/$WORK
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$d/pilot_01:$d/pilot_02_mppi:$d/pilot_03_actor:$d/pilot_04_collection:$d/pilot_05_ego"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TZ=Asia/Shanghai
cache="$d/cache"
mkdir -p "$cache"/{matplotlib,cuda}
export TMPDIR="$cache" TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache" MPLCONFIGDIR="$cache/matplotlib" CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache" TORCH_EXTENSIONS_DIR="$cache/extensions"
case "$WORK" in T25A) export MASTER_PORT=26500;; T25B) export MASTER_PORT=26501;; P25A) export MASTER_PORT=26502;; P25B) export MASTER_PORT=26503;; esac
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "$@"
