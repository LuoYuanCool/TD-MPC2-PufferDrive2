#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
test -s pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt
mkdir -p correction logs
exec 9>correction/collection.lock
flock -n 9
date -Is
if ! test -s correction/cache.pt; then
    pids=()
    for k in 0 1 2 3; do
        bash run.sh collect17.py shard "$k" 4 >"logs/collect08_$k.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    test "$failed" -eq 0
    bash run.sh collect17.py pack
fi
bash run.sh correct17.py warm
for j in {0..8}; do
    date -Is
    bash run.sh collect17.py round "$j"
    bash run.sh correct17.py "$j"
done
test -s correction/round9.pt
test -s correction/policy.pt
test -s correction/stats/summary.csv
bash run.sh collect17.py final
bash run.sh maneuver17.py
date -Is
echo 'Completed correction and final autonomous collection'
