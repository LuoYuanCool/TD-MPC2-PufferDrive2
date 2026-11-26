#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>logs/run.lock
flock -n 9 || { echo 'Target PPO run already active'; exit 75; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LAZY_LEGACY_OP=0 TORCHINDUCTOR_COMPILE_THREADS=8 TORCHDYNAMO_INLINE_INBUILT_NN_MODULES=1
export TORCHINDUCTOR_CACHE_DIR=/home/liangshuang/tdmpc2/.inductor-cache
py=/home/liangshuang/tdmpc2/.venv/bin/python
"$py" -u train_target.py >>logs/console.log 2>&1
"$py" -u finish_ppo.py >>logs/comparison.log 2>&1

