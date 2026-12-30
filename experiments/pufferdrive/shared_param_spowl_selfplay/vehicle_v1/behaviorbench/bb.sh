#!/bin/bash
set -euo pipefail
umask 077
B=$(cd "$(dirname "$0")" && pwd)
V=$(dirname "$B")
A=$(readlink -f "$B/storage")
U=$B/upstream
T=$HOME/tdmpc2/.venv/bin/python
W=/mnt/data16T/liangshuang-pufferdrive/womd
export B V A U T W
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$B:$U:$B/deps" TORCHINDUCTOR_CACHE_DIR="$A/cache" MPLBACKEND=Agg MPLCONFIGDIR="$A/cache/mpl"
cd "$U"
exec "$T" -Bu "$@"
