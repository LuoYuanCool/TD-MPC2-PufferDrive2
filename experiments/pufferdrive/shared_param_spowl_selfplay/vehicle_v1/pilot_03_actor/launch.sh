#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p logs
exec 9>logs/queue.lock
flock -n 9 || { echo "Existing pilot_03 queue running"; exit 73; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec >>logs/queue.log 2>&1
echo "QUEUE $(date -Is) PID $$ GPU $CUDA_VISIBLE_DEVICES"
trap 'echo "EXIT $(date -Is) status=$?"' EXIT
./run.sh calibrate03.py
for group in R0 R1; do
    ./run.sh train03.py --group "$group"
    for step in 315000 320000 325000 330000; do
        ./run.sh eval03.py --group "$group" --step "$step" --cohort fixed
    done
    for c in independent fresh; do
        ./run.sh eval03.py --group "$group" --step 330000 --cohort "$c"
    done
done
CUDA_VISIBLE_DEVICES='' ./run.sh stats03.py
CUDA_VISIBLE_DEVICES='' ./run.sh stats03training.py
CUDA_VISIBLE_DEVICES='' ./run.sh report03.py
echo "COMPLETE $(date -Is)"
