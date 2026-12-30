#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec >>logs/fitC.log 2>&1
trap 'code=$?; echo "$(date -Is) exit=$code"' EXIT
echo "$(date -Is) starting"
pids=()
for k in 0 1 2 3; do
    if ! test -s "data/part$k.pt"; then
        bash run.sh select09.py "$k" >>"logs/pool$k.log" 2>&1 &
        pids+=("$!")
    fi
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
test "$rc" = 0
bash run.sh select09.py merge
bash run.sh train09.py C
bash run.sh sim09.py C dev C/actor.pt
bash run.sh score09.py --split dev --runs A B C
echo "$(date -Is) complete"
