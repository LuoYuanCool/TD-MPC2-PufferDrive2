#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
./run.sh preflight02.py
./run.sh testeval02.py
./run.sh freeze02.py
exec ./frozen.sh
