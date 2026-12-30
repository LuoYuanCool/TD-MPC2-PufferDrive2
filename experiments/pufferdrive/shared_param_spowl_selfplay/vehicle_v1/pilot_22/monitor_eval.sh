#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>logs/monitor-eval.lock
flock -n 8
export CUDA_VISIBLE_DEVICES=''
for a in U F E;do
 for k in 110000 120000;do
   if [[ $k == 110000 ]];then
    until test -s "$a/data/summary110000.json" && test -s "$a/pilot_01/D/checkpoints/step-00110000.pt" && test -s "$a/data/110000.json";do sleep 30;done
    for x in 109000 110000;do
     if [[ $x == 109000 ]];then modes=panel;else modes="raw param panel";fi
     bash run.sh eval22.py "$a" "$x" dev $modes >>logs/$a.eval 2>&1
    done
   else
    until test -s "$a/pilot_01/D/checkpoints/resume-00120000.pt";do sleep 30;done
   fi
   echo DIAG "$a" "$k" "$(date -Is)"
   bash run.sh eval22.py "$a" "$k" diagnostic raw
   bash run.sh probe22.py "$k" "$a"
   bash run.sh score22.py "$a" "$k"
 done
done
echo done
