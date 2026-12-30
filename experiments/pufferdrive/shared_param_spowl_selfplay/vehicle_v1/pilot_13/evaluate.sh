#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out=runs/s1/C
for k in 210000 225000 250000 275000 300000; do
    printf -v ck '%s/checkpoints/step-%08d.pt' "$out" "$k"
    until [[ -s "$ck" ]]; do
        tmux has-session -t '=pilot13C' || exit 1
        sleep 10
    done
    if [[ ! -s "$out/eval/$k/dev.csv" ]]; then
        ./run.sh eval13.py "$ck" dev
        ./run.sh score13.py
    fi
done
for split in replication test self; do
    if [[ ! -s "$out/eval/300000/$split.csv" ]]; then
        ./run.sh eval13.py "$ck" "$split"
    fi
done
./run.sh score13.py --final
echo 'Scores ready'
./run.sh mechanism13.py > runs/mechanism.log 2>&1
echo 'Diagnostics ready'
