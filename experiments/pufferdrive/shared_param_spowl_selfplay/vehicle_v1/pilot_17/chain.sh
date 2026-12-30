#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/chain.lock
flock -n 9 || exit 2
echo "$$" >logs/pid
trap 'echo "END $(date -Is) status=$?"' EXIT
export CUDA_VISIBLE_DEVICES=0
for phase in common D; do
    echo "$phase $(date -Is)"
    bash run.sh pilot_01/train.py --group "$phase"
    test -s "pilot_01/$phase/logs/complete.json"
done
bash late.sh
bash correction.sh
bash evaluate.sh
echo "PILOT17_COMPLETE $(date -Is)"
