#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec >>logs/paired.log 2>&1
trap 'code=$?; echo "$(date -Is) exit=$code"' EXIT
echo "$(date -Is) starting"
bash run.sh train09.py init
bash run.sh train09.py warm
bash run.sh train09.py B
bash run.sh sim09.py B dev B/actor.pt >logs/devB.log 2>&1 &
devpid=$!
# Run the exact same select and fit protocol. Score only after both dev jobs finish.
pids=()
for k in 0 1 2 3;do
  bash run.sh select09.py "$k" >"logs/pool$k.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
bash run.sh select09.py merge
bash run.sh train09.py C
bash run.sh sim09.py C dev C/actor.pt >logs/devC.log 2>&1
wait "$devpid"
bash run.sh score09.py --split dev --runs A B C
bash final.sh
echo "$(date -Is) complete"
