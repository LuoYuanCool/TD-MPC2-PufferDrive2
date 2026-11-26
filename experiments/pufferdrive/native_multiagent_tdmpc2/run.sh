#!/usr/bin/env bash
set -eu -o pipefail
cd -- "$(dirname -- "$0")"
exec 9>logs/run.lock
flock -n 9 || { echo "This experiment is already running"; exit 1; }
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=/home/liangshuang/tdmpc2/.inductor-cache TORCHINDUCTOR_COMPILE_THREADS=8
export TORCHDYNAMO_INLINE_INBUILT_NN_MODULES=1 LAZY_LEGACY_OP=0 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
PY=/home/liangshuang/tdmpc2/.venv/bin/python
if [[ ! -s logs/complete.json ]]; then
    "$PY" -u training.py >>logs/console.log 2>&1
fi
"$PY" -u report.py >>logs/console.log 2>&1
