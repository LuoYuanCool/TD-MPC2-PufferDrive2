#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 7>logs/early_dev.lock
flock -n 7
for k in 10000 20000 30000 40000;do
  path=$(printf "D/pilot_01/common/checkpoints/step-%08d.pt" "$k")
  until [[ -s "$path" && -s "D/data/summary$k.json" ]];do sleep 30;done
  CUDA_VISIBLE_DEVICES="" bash run.sh locate.py D dev "$k"
done
