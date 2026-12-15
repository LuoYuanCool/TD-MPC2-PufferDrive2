#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 8>logs/m2_closed.lock
flock -n 8
export CUDA_VISIBLE_DEVICES=0
for step in 260000 280000 300000; do
  until test -s "R/evaluations/$step/default_actor.json"; do sleep 60; done
  if ! test -s "analysis/m2_closed/$step.json"; then
    ./run.sh m2_closed.py --step "$step"
  fi
done
./run.sh m2_closed.py
