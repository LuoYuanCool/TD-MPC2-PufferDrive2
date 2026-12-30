#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
exec 7>logs/passive.lock
flock -n 7
task(){ echo "$(date -Is)" "$@"; nice -n 10 bash run.sh "$@"; }
task weak21.py D20 100000 110000 120000 130000 140000
task probe21.py D20
task score21.py D20 50000 D20_140000
task score21.py H 50000 D20_140000
for k in 120000 140000;do
 for a in D A;do
  while [[ ! -s logs/$a.$k.done ]];do
    if [[ -f logs/stop ]];then exit 0;fi
    if ! flock -n logs/train21.lock true;then sleep 60;else exit 2;fi
  done
  if [[ $k == 120000 ]];then steps="105000 110000 115000 120000";else steps="125000 130000 135000 140000";fi
  task weak21.py "$a" $steps
  if [[ $k == 140000 ]];then
   task probe21.py "$a"
   task score21.py "$a" 50000 D20_140000 "${a}_140000"
  fi
 done
done
for a in D20 H D A;do task score21.py "$a" D_140000 A_140000;done
date -Is >logs/passive.done
