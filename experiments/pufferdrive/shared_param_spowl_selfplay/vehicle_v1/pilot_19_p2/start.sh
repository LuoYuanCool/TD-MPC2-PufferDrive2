#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/early.lock
flock -n 9
trap 'echo "EARLY_EXIT $? $(date -Is)"' EXIT
grep -q HISTORY_OK logs/history.log
grep -q RESUME_OK logs/res.log
test -s logs/first.json
for a in B1 B0;do bash run.sh prepare.py "$a";done
bash cmd.sh B1 B1/pilot_01/train.py --group common --until 10000 >>logs/B1.log 2>&1 & p=$!
bash cmd.sh B0 B0/pilot_01/train.py --group common --until 50000 >>logs/B0.log 2>&1 & q=$!
wait "$p"
echo "B1_READY $(date -Is)"
wait "$q"
echo "B0_READY $(date -Is)"
