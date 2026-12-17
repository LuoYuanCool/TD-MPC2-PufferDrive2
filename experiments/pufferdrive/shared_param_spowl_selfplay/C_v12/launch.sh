#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p logs build configs reports analysis artifacts figures
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec ./run.sh pipeline.py >>logs/pipeline.log 2>&1
