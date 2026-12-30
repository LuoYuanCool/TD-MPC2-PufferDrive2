#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>logs/queue.lock
flock -n 9
exec >>logs/queue.log 2>&1
trap 'echo "$(date -Is) exit=$?"' EXIT
for group in G0 G1 G2 G3; do
    echo "$(date -Is) start $group"
    ./run.sh train06.py "$group" >>"logs/$group.log" 2>&1
    echo "$(date -Is) evaluate $group"
    for policy in ema raw; do
        ./run.sh eval06.py "$group" --variant "$policy"
    done
done
echo "$(date -Is) complete"
