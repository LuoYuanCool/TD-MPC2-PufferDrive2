#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
cache="$PWD/cache"
mkdir -p "$cache"/{matplotlib,cuda} out logs
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TZ=Asia/Shanghai
export PYTHONPATH="$PWD:$PWD/../pilot_14_p1:$PWD/../pilot_13:$PWD/../pilot_12:$PWD/../pilot_11:$PWD/..:$PWD/../.."
export TMPDIR="$cache" TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache" MPLCONFIGDIR="$cache/matplotlib" CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache" TORCH_EXTENSIONS_DIR="$cache/extensions"

exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "$@"