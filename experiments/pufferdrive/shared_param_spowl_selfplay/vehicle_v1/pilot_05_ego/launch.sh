#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p logs reports
exec 9>logs/queue.lock
flock -n 9 || { echo "Pilot05 already running"; exit 73; }
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec >> logs/queue.log 2>&1
echo "BEGIN $(date -Is) PID $$ GPU $CUDA_VISIBLE_DEVICES"
trap 'echo "EXIT $(date -Is) status=$?"' EXIT
if [[ ! -f reports/acceptance05.json ]]; then
  CUDA_VISIBLE_DEVICES='' ./run.sh acceptance05.py
fi
if [[ ! -f reports/actor_short.json ]]; then
  ./run.sh eval05.py --step 330000 --short
fi
./run.sh eval05.py --step 330000
CUDA_VISIBLE_DEVICES='' ./run.sh stats05.py --initial
echo "BASELINE_COMPLETE $(date -Is)"
./run.sh train05.py
./run.sh export05.py
for step in 340000 345000 350000; do
    for variant in raw ema; do
        ./run.sh eval05.py --step "$step" --variant "$variant"
    done
done
for variant in raw ema; do
    for setname in fixed independent fresh; do
        ./run.sh self05.py --cohort "$setname" --variant "$variant"
    done
done
CUDA_VISIBLE_DEVICES='' ./run.sh stats05.py
CUDA_VISIBLE_DEVICES='' ./run.sh report05.py
echo "COMPLETE $(date -Is)"
