#!/usr/bin/env bash
# Run one paired seed at a time. Explicit checkpoint and result paths permit resuming.
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>runs/pilot11.lock
flock -n 9
sha256sum -c runs/sources.sha256
for seed in "$@"; do
    root=runs/s$seed
    mkdir -p "$root"
    for group in A B C D; do
        out=$root/$group
        echo "$(date -Is) seed=$seed group=$group"
        nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
        nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
        df -h . runs/
        ./run.sh train11.py --group "$group" --seed "$seed"
        test -f "$out/logs/complete.json"
        for k in 50000 100000 150000 200000 250000 300000; do
            ck=$(printf '%s/checkpoints/step-%08d.pt' "$out" "$k")
            if [[ ! -f "$out/eval/$k/dev.csv" ]]; then
                ./run.sh eval11.py "$ck" dev
            fi
            if (( k % 100000 == 0 )) && [[ ! -f "$out/eval/$k/diag.json" ]]; then
                ./run.sh diag11.py "$ck"
            fi
        done
        for split in self test replication; do
            if [[ ! -f "$out/eval/300000/$split.csv" ]]; then
                ./run.sh eval11.py "$ck" "$split"
            fi
        done
        ./run.sh summary11.py "$root"
        ./run.sh metrics11.py "$root"
    done
    echo "$(date -Is) paired seed $seed finished"
done
