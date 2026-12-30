#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec >>logs/test.log 2>&1
trap 'code=$?; echo "$(date -Is) exit=$code"' EXIT
echo "$(date -Is) starting final split"
pids=()
for arm in B C;do
  test -s "$arm/policy.pt"
  bash run.sh sim09.py "$arm" test "$arm/actor.pt" > "logs/test$arm.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
bash run.sh score09.py --split test --runs A B C
echo "$(date -Is) complete"
