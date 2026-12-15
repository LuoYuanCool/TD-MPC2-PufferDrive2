#!/usr/bin/env bash
# Read-only on learner output, starts work only after a complete branch.
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 8>logs/driving_queue.lock
flock -n 8
export CUDA_VISIBLE_DEVICES=0
until test -s R/logs/complete.json; do sleep 60; done
if ! test -s analysis/crossplay/effects.csv; then
   ./run.sh crossplay.py
fi
./run.sh driving_report.py --cross-only
until test -s I/logs/complete.json; do sleep 60; done
./run.sh driving_report.py
