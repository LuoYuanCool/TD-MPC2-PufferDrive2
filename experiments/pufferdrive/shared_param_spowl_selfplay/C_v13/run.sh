#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TZ=Asia/Shanghai
cache="$PWD/build/cache"
mkdir -p build/testing "$cache"/{tmp,inductor,triton,matplotlib,cuda}
export TMPDIR="$cache/tmp" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" MPLCONFIGDIR="$cache/matplotlib" CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache" TORCH_EXTENSIONS_DIR="$cache/extensions"
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "${@:-pipeline.py}"
