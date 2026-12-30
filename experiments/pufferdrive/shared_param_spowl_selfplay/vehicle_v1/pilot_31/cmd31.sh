#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
case "$ARM" in D|B) ;; *) exit 3;; esac
export WORK=P31$ARM MODE=D PYTHONHASHSEED=0
d=$PWD/$WORK
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$d/pilot_01:$d/pilot_02_mppi:$d/pilot_03_actor:$d/pilot_04_collection:$d/pilot_05_ego"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TZ=Asia/Shanghai
cache="$d/cache"
mkdir -p "$cache"/{matplotlib,cuda}
export TMPDIR="$cache" TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache" MPLCONFIGDIR="$cache/matplotlib" CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache" TORCH_EXTENSIONS_DIR="$cache/extensions"
export MASTER_PORT=29631
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "$@"
