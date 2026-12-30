#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/full.lock
flock -n 9
echo $$ >logs/full.pid
trap 'echo "FORMAL_EXIT $? $(date -Is)"' EXIT
export CUDA_VISIBLE_DEVICES=0
date -Is
while ! grep -q '^SHARED_READY' logs/base.log; do
  kill -0 "$(cat logs/pid)" 2>/dev/null || { echo 'Shared chain stopped'; exit 1; }
  sleep 30
done
test -s correction/data0.pt
test -s eval/rosters/lock.json
bash run.sh formal18.py setup
bash run.sh formal18.py A >>logs/formal_A.log 2>&1 & pa=$!
bash run.sh formal18.py B >>logs/formal_B.log 2>&1 & pb=$!
pids=("$pa" "$pb")
while ! test -s formal/A/limits.json; do
  kill -0 "$pa" 2>/dev/null || { tail -10 logs/formal_A.log; exit 1; }
  sleep 3
done
for arm in D C; do
  bash run.sh formal18.py "$arm" >>"logs/formal_$arm.log" 2>&1 & pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
test "$status" = 0
echo "END_CORRECTION $(date -Is)"
bash run.sh track18.py formal
bash run.sh retention18.py
bash evaluate18.sh
echo "PILOT18_COMPLETE $(date -Is)"
