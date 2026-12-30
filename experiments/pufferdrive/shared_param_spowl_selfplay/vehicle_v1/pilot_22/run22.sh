#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>logs/run.lock
flock -n 8
trap 'echo EXIT $? "$(date -Is)"' EXIT
export MODE=D
test ! -e stage1_gate.json
export TZ=Asia/Shanghai
if [[ $1 == start ]];then
 mkdir logs/P22-seed1-20261224-100k
else
 test "$1" = resume && test -d logs/P22-seed1-20261224-100k || exit 22
fi
echo $$ >logs/controller.pid
bash run.sh watch22.py $$ >"logs/watch-$$.log" 2>&1 8>&- &
bash run.sh gate22.py verify
for a in U F E;do
 ck="$a/pilot_01/D/checkpoints"
 echo "$a.120000" > logs/phase
 echo BEGIN "$a" "$(date -Is)"
 if [[ ! -s "$ck/resume-00120000.pt" ]];then
  bash cmd.sh "$a" "$a/pilot_01/train.py" --group D --until 120000 >>"logs/$a.log" 2>&1
 fi
 test -s "$ck/resume-00120000.pt"
 bash run.sh audit22.py "$a" 120000
 for k in 109000 110000 119000 120000;do
   if [[ $k == *0000 ]];then modes="raw param panel";else modes="panel";fi
   CUDA_VISIBLE_DEVICES='' bash run.sh eval22.py "$a" "$k" dev $modes >>logs/$a.eval 2>&1
 done
 date -Is >logs/$a.done
done
echo single >logs/phase
bash run.sh gate22.py single
echo eligible_UE >logs/phase
