#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source gate.sh
exec 9>logs/run.lock
flock -n 9
trap 'echo "LONG_EXIT $? $(date -Is)"' EXIT
stage(){
  local d=$1 k=$2 f=$3
  shift 3
  echo "$a.$k" >logs/phase
  if [[ ! -s "$a/$d/logs/complete.json" ]];then
    gpu_wait
    echo "BEGIN $(date -Is) $a $d"
    bash cmd.sh "$a" "$a/$f" "$@" >>logs/$a.log 2>&1
  fi
  if [[ ! -s "$a/$d/logs/complete.json" ]];then exit 75;fi
  bash run.sh audit20.py "$a" "$k" >logs/$a.audit.$k
  bash cmd.sh "$a" verify20.py stage "$a" "$k"
  echo "END $(date -Is) $a $d"
}
for a in $(python3 -c 'import json; print(*json.load(open("selection.json"))["full"])');do
  [[ ! -s logs/$a.complete ]] || continue
  stage pilot_01/common 100000 pilot_01/train.py --group common
  stage pilot_01/D 300000 pilot_01/train.py --group D
  stage pilot_02_mppi/T1 310000 pilot_02_mppi/train02.py --group T1 --end 310000
  stage pilot_03_actor/R0 330000 pilot_03_actor/train03.py --group R0
  stage pilot_05_ego/R0-LR 350000 pilot_05_ego/train05.py
  if [[ ! -s "$a/pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt" ]];then
     gpu_wait; bash cmd.sh "$a" export17.py
  fi
  for k in 300000 350000;do
    gpu_wait; bash cmd.sh "$a" objective20.py "$a" "$k"
  done
  date -Is >logs/$a.complete
done
date -Is >logs/long.ok
