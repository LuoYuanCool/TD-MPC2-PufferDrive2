#!/bin/bash
set -eu
exec 8>logs/p0.lock
flock -n 8
test -s evidence/parent.sha
export MODE=D
for a in Old Fcheck Ucheck Echeck Twin Split;do
  if test -s logs/$a.ok;then continue;fi
  echo "$a" "$(date -Is)"
  u=100016
  if [[ $a == Twin ]];then u=100032;fi
  if ! test -s "$a/pilot_01/D/checkpoints/resume.pt";then
   bash cmd.sh "$a" "$a/pilot_01/train.py" --group D --until "$u" >>logs/$a.log 2>&1
  fi
  if [[ $a == Split ]];then bash cmd.sh "$a" "$a/pilot_01/train.py" --group D --until 100032 >>logs/$a.log 2>&1;fi
  date -Is >logs/$a.ok
done
bash run.sh resume22.py
