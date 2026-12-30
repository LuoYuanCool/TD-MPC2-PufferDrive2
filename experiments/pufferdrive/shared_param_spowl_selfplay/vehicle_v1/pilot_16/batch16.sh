#!/usr/bin/env bash
# Paired scratch seed. Each run owns a new directory and evaluates its fixed endpoint.
set -euo pipefail
cd -- "$(dirname -- "$0")"
seed=$1
group=$2
out="runs/s$seed/$group"
date -Is
./run.sh train16.py --seed "$seed" --group "$group"
test -s "$out/logs/complete.json"
for k in 300000 50000 100000 150000 200000 250000; do
    ck=$(printf '%s/checkpoints/step-%08d.pt' "$out" "$k")
    splits="devself dev"
    if [[ $k == 300000 ]]; then
        splits="self test replication devself dev"
    fi
    for split in $splits; do
        if [[ ! -s "$out/eval/$k/$split.csv" ]]; then
            ./run.sh eval16.py "$ck" "$split"
        fi
    done
done
date -Is
