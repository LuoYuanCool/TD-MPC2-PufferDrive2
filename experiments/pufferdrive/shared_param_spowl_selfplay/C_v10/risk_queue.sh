#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/risk_queue.lock
flock -n 9
export CUDA_VISIBLE_DEVICES=0
for name in shared250 R275 R300 G300; do
    case "$name" in
        shared250) group=shared; step=250000;;
        R275) group=R; step=275000;;
        R300) group=R; step=300000;;
        G300) group=G; step=300000;;
    esac
    if [[ -s analysis/risk/${name}_timing.json ]]; then continue; fi
    echo "$(date) awaiting $group $step"
    while [[ ! -s $group/checkpoints/step-00${step}.pt ]]; do sleep 25; done
    ./run.sh risk_roll.py "$name"
done
./run.sh risk_stats.py
./run.sh risk_report.py
