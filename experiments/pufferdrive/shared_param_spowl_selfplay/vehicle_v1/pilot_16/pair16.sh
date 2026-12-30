#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
seed=$1
mkdir "runs/s$seed"
sha256sum -c runs/inputs.sha256
date -Is
for g in A B; do
    bash batch16.sh "$seed" "$g" >"runs/logs/s$seed-$g.log" 2>&1 &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
if (( rc != 0 )); then
    echo 'Training or evaluation error. Review per-group logs.'
    exit 1
fi
./run.sh summary16.py "runs/s$seed"
date -Is
