#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>logs/run.lock
flock -n 8
trap 'echo EXIT $? "$(date -Is)"' EXIT
export MODE=D TZ=Asia/Shanghai
bash run.sh watch22.py $$ >"logs/watch-$$.log" 2>&1 8>&- &
for k in 120000 140000;do
 if [[ $k == 120000 ]];then
  if [[ -s evidence/early.json ]];then continue;fi
  arms=UE
 else arms="UE F";fi
 bash run.sh joint22.py "$k"
 for a in $arms;do
  echo "$a.$k" >logs/phase
  ck="$a/pilot_01/D/checkpoints"
  if [[ ! -s "$ck/resume-$(printf '%08d' "$k").pt" ]];then
    bash cmd.sh "$a" "$a/pilot_01/train.py" --group D --until "$k" >>"logs/$a.log" 2>&1
  fi
  test -s "$ck/resume-$(printf '%08d' "$k").pt"
  bash run.sh audit22.py "$a" "$k"
  for j in $((k-10000)) "$k";do
   export CUDA_VISIBLE_DEVICES=''
   bash run.sh eval22.py "$a" "$((j-1000))" dev panel >>logs/$a.eval 2>&1
   bash run.sh eval22.py "$a" "$j" dev raw param panel >>logs/$a.eval 2>&1
   bash run.sh eval22.py "$a" "$j" diagnostic raw >>logs/diag.ue 2>&1
   unset CUDA_VISIBLE_DEVICES
  done
 done
 if [[ $k == 120000 ]];then bash run.sh joint22.py early;fi
done
echo joint_four_nodes >logs/phase
