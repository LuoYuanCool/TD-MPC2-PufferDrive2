#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>logs/train21.lock
flock -n 8
trap 'echo "EXIT $? $(date -Is)"' EXIT
export MODE=D
bash run.sh gate21.py verify
test ! -s stage1_gate.json
for k in 120000 140000;do
 for a in D A;do
  marker=logs/$a.$k.done
  [[ ! -s $marker ]] || continue
  echo "$a.$k" >logs/phase
  echo "$(date -Is) BEGIN $a $k"
  ck="$a/pilot_01/D/checkpoints"
  if [[ ! -s $ck/resume-$(printf '%08d' $k).pt ]];then
   while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -1) < 7800 ));do sleep 60;done
   bash cmd.sh "$a" "$a/pilot_01/train.py" --group D --until "$k" >>logs/$a.log 2>&1
  fi
  test -s "$ck/resume-$(printf '%08d' $k).pt"
  bash run.sh check21.py "$a" "$k"
  if [[ $k == 120000 ]];then steps="105000 110000 115000 120000";else steps="125000 130000 135000 140000";fi
  CUDA_VISIBLE_DEVICES='' bash run.sh locate.py "$a" dev $steps >>logs/$a.dev.log 2>&1
  date -Is >"$marker"
 done
 if [[ $k == 120000 ]];then
  echo "early" >logs/phase
  bash run.sh gate21.py early
 fi
done
echo 'screen' >logs/phase
rc=0; bash run.sh gate21.py screen || rc=$?
if [[ $rc == 36 ]];then
  echo 'confirm' >logs/phase
  for a in D20 A D;do
    CUDA_VISIBLE_DEVICES='' bash run.sh locate.py "$a" confirm 110000 120000 130000 140000
  done
  bash run.sh gate21.py confirm
elif [[ $rc != 0 ]];then exit "$rc";fi
echo stage1_analysis >logs/phase
