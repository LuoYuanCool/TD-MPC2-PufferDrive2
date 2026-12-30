#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export ARM="$1" CUDA_VISIBLE_DEVICES=0
shift
d=$PWD/$ARM
export PYTHONPATH="$d/pilot_01:$d/pilot_02_mppi:$d/pilot_03_actor:$d/pilot_04_collection:$d/pilot_05_ego"
exec bash run.sh "$@"
