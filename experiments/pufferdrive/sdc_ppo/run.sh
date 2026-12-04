#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$here"
mkdir -p logs smoke/logs
exec 9>logs/run.lock
flock -n 9 || { echo "SDC-PPO is already running."; exit 1; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$repo/.venv/bin/python" train.py smoke 2>&1 | tee -a smoke/logs/workflow.log
"$repo/.venv/bin/python" train.py formal 2>&1 | tee -a logs/workflow.log
"$repo/.venv/bin/python" report.py 2>&1 | tee -a logs/workflow.log
