#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
exec ./run.sh pipeline.py >> logs/pipeline.log 2>&1
