#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p logs
exec 9>logs/queue.lock
flock -n 9 || { echo "pilot_04 queue already running"; exit 73; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec >>logs/queue.log 2>&1
echo "QUEUE $(date -Is) PID $$ GPU $CUDA_VISIBLE_DEVICES"
trap 'echo "EXIT $(date -Is) status=$?"' EXIT
for group in M25 A0; do
    ./run.sh train04.py --group "$group"
done
# Prioritize the two raw branches before evaluating the shadows.
for variant in raw ema; do
    for group in M25 A0; do
        for step in 330000 340000 345000 350000; do
            if [[ $step == 330000 && ( $variant == ema || $group == M25 ) ]]; then continue; fi
            for c in fixed independent fresh; do
                ./run.sh eval04.py --group "$group" --step "$step" --cohort "$c" --variant "$variant"
            done
        done
    done
done
CUDA_VISIBLE_DEVICES='' ./run.sh stats04.py
CUDA_VISIBLE_DEVICES='' ./run.sh stats04training.py
./run.sh export04.py
CUDA_VISIBLE_DEVICES='' ./run.sh report04.py
echo "COMPLETE $(date -Is)"
