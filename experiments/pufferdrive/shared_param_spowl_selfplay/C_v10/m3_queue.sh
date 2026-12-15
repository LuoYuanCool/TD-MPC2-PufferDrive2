#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 8>logs/m3.lock
flock -n 8
export CUDA_VISIBLE_DEVICES=0
until test -s R/logs/complete.json; do sleep 30; done
# Stagger branch counterfactual batches on the only GPU.
until test -s analysis/risk/R300_timing.json; do sleep 30; done
if ! test -s analysis/m3/runtime.json; then
    ./run.sh m3.py
fi
./run.sh m3_report.py
