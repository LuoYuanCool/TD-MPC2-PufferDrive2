#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
experiment="$(pwd)"
project="$(realpath ../../..)"
mkdir -p logs
exec 8>logs/experiment.lock
flock -n 8
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=8
export TORCHINDUCTOR_CACHE_DIR="$experiment/.inductor-cache" TORCHDYNAMO_INLINE_INBUILT_NN_MODULES=1 LAZY_LEGACY_OP=0
py="${SPOWL_PYTHON:-$project/.venv/bin/python}"
if [[ ! -f logs/complete.json ]]; then
    "$py" -u test_spowl.py >>logs/tests.log 2>&1
    "$py" -u train.py --smoke >>logs/smoke-console.log 2>&1
    "$py" -u test_spowl.py --smoke-checkpoint >>logs/tests.log 2>&1
    "$py" -u train.py >>logs/console.log 2>&1
fi
if [[ ! -f evaluations/baseline/step-10000000.json ]]; then
    "$py" -u evaluate.py 10000000 baseline >>logs/evaluation.log 2>&1
fi
"$py" -u report.py >>logs/report.log 2>&1
if [[ "${SPOWL_PUBLISH:-0}" == 1 ]]; then
    bash publish.sh >>logs/publish.log 2>&1
fi
