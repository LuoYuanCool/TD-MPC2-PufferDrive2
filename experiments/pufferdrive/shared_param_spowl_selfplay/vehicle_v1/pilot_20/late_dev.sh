#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 7>logs/late_dev.lock
flock -n 7
for k in 100000 120000 200000 {250000..350000..10000};do
  until [[ -s "D/data/summary$k.json" ]];do
    [[ ! -s logs/D.late.dev ]] || exit 0
    sleep 45
  done
  CUDA_VISIBLE_DEVICES="" bash run.sh locate.py D dev "$k"
done
date -Is >logs/D.late.rolling
