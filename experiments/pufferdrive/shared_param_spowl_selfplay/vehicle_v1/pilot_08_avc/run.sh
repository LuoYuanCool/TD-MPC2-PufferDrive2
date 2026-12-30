#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TZ=Asia/Shanghai
cache="$PWD/build/cache"
mkdir -p "$cache"/{matplotlib,cuda} logs configs data
export PYTHONPATH="$PWD:$PWD/../pilot_06_risk:$PWD/../pilot_02_mppi:$PWD/../pilot_01:$PWD/..:$PWD/../..:$PWD/../pilot_03_actor:$PWD/../pilot_04_collection:$PWD/../pilot_05_ego:${PYTHONPATH:-}"
export TMPDIR="$cache" TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache" MPLCONFIGDIR="$cache/matplotlib" CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache" TORCH_EXTENSIONS_DIR="$cache/extensions"
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "$@"
