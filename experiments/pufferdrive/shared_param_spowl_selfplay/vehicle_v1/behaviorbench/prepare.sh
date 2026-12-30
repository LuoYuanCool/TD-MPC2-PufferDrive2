#!/bin/bash
set -euo pipefail
umask 077
B=$(cd "$(dirname "$0")" && pwd)
A=$(readlink -f "$B/storage")
export B A U="$B/upstream" V="$(dirname "$B")" T="$HOME/tdmpc2/.venv/bin/python"
export PYTHONPATH="$B:$A/convert_deps:$A/scenariomax-source:$U:$B/deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
cd "$U"
exec "$T" -Bu "$B/prepare.py" "$@"
