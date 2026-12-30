#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export WORK=job ARM=Pilot27
d=$PWD/$WORK
models="$PWD/../pilot_19_p2/C0"
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$models/pilot_01:$models/pilot_02_mppi:$models/pilot_03_actor:$models/pilot_04_collection:$models/pilot_05_ego"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TZ=Asia/Shanghai
cache="$d/cache"
mkdir -p "$cache"/{matplotlib,cuda}
export TMPDIR="$cache" TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache" MPLCONFIGDIR="$cache/matplotlib" CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache" TORCH_EXTENSIONS_DIR="$cache/extensions"
export MASTER_PORT=27031
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u "$@"
