#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
./run.sh eval02.py --group B --step 300000 --mode A --cohort fixed
