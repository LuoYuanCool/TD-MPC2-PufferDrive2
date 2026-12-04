#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$here"
mkdir -p logs
exec 9>logs/run.lock
flock -n 9 || { echo "The SDC-PPO continuation is already running."; exit 1; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$repo/.venv/bin/python" -B continue_ppo.py 2>&1 | tee -a logs/workflow.log
