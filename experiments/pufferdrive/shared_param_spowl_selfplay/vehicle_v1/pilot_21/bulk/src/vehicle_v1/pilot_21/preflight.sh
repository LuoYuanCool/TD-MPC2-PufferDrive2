#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/test.lock
flock -n 9
test -s evidence/control.json
export MODE=D
for trial in Twin:100032 Split:100016 Split:100032 Acheck:100016;do
 a=${trial%:*}; n=${trial#*:}
 if [[ -s logs/$a.$n.done ]];then continue;fi
 echo "$a.$n" >logs/phase
 echo "START $(date -Is) $a $n"
 bash cmd.sh "$a" "$a/pilot_01/train.py" --group D --until "$n" >>"logs/$a.log" 2>&1
 date -Is >logs/$a.$n.done
done
CUDA_VISIBLE_DEVICES='' bash run.sh resume_check.py
date -Is >logs/test.done
