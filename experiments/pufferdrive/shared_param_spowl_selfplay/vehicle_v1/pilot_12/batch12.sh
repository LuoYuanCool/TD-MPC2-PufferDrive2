#!/usr/bin/env bash
# One matched seed. P11 A stays the only unmodified 300K control.
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>runs/pilot12.lock
flock -n 9
echo "$(date -Is) waiting for Pilot11 A evaluation and queue shutdown"
while [[ ! -s runs/pilot11-A-evaluated ]]; do sleep 10; done
test ! -e ../pilot_11/runs/s1/B
base=runs/s1
ref="$PWD/../pilot_11/runs/s1/A"
for k in 200000 250000 300000; do
    mkdir -p "$base/A/eval/$k"
    splits=(dev)
    if [[ $k == 300000 ]]; then splits+=(self self_all test replication); fi
    for split in "${splits[@]}"; do
        input="$ref/eval/$k/$split.csv"
        dst="$base/A/eval/$k/$split.csv"
        test -s "$input"
        if [[ ! -e "$dst" ]]; then ln -s "$input" "$dst"; fi
        test "$input" -ef "$dst"
    done
done

train() {
    local group="$1"
    echo "$(date -Is) starting $group"
    sha256sum --quiet -c runs/sources.sha256
    nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
    df -h . runs/
    ./run.sh train12.py --group "$group"
}

reward() {
    local arm="$1" step="$2" ck
    printf -v ck '%s/%s/checkpoints/step-%08d.pt' "$base" "$arm" "$step"
    if [[ ! -s $base/$arm/eval/$step/reward.csv ]]; then ./run.sh reward12.py "$ck"; fi
}

if [[ ! -s runs/replay_check/logs/complete.json ]]; then train A; fi
./run.sh verify12.py
for k in 200000 250000 300000; do reward A "$k"; done
for group in C B D; do
    out="$base/$group"
    if [[ ! -s $out/logs/complete.json ]]; then
        ./run.sh results12.py
        train "$group"
        test -s "$out/logs/complete.json"
    fi
    for k in 250000 300000; do
        printf -v ck '%s/checkpoints/step-%08d.pt' "$out" "$k"
        if [[ ! -s $out/eval/$k/dev.csv ]]; then ./run.sh ../pilot_11/eval11.py "$ck" dev; fi
        reward "$group" "$k"
    done
    for split in self test replication; do
        if [[ ! -s $out/eval/300000/$split.csv ]]; then ./run.sh ../pilot_11/eval11.py "$ck" "$split"; fi
    done
    echo "$(date -Is) $group 300K evaluated"
done
./run.sh results12.py
date -Is > runs/pilot12-s1-complete
