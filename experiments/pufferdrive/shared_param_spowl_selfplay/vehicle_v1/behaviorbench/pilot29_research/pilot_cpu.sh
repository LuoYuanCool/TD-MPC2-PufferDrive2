#!/bin/bash
set -eu
ulimit -c 0
Z=$(cd "$(dirname "$0")" && pwd)
V=$(dirname "$(dirname "$Z")")
cd "$V/pilot_29"
export WORK=P29 ARM=P29 MODE=D
d=$PWD/$WORK
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$d/pilot_01:$d/pilot_02_mppi:$d/pilot_03_actor:$d/pilot_04_collection:$d/pilot_05_ego:$Z"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TZ=Asia/Shanghai
export TMPDIR="$Z/../storage/cache/pilot29_research"
mkdir -p "$TMPDIR"
export MPLCONFIGDIR="$TMPDIR" XDG_CACHE_HOME="$TMPDIR"
exec "$HOME/tdmpc2/.venv/bin/python" -Bu "$@"
