#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source gate.sh
exec 9>logs/run.lock
flock -n 9
trap 'echo "RESULT_EXIT $? $(date -Is)"' EXIT
for a in $(python3 -c 'import json;print(*json.load(open("selection.json"))["full"])');do
  test -s logs/$a.complete
  echo "$a.correction" >logs/phase
  if [[ ! -s "$a/formal/A/complete.json" ]];then
    export P20_CORR=$a
    for p in correction formal;do
       mkdir -p "bulk/$a/$p"
       if [[ ! -e $a/$p ]];then ln -s "$PWD/bulk/$a/$p" "$a/$p";fi
    done
    if [[ ! -s "$a/correction/cache.pt" ]];then
        gpu_wait
        printf '%s\n' 0 1 2 3 | xargs -n1 -P4 bash -c 'bash run.sh collect17.py shard "$0" 4 >>"logs/${P20_CORR}_collect_$0.log" 2>&1'
        bash run.sh collect17.py pack
    fi
    if [[ ! -s "$a/correction/warm.pt" ]];then bash run.sh correct17.py warm;fi
    if [[ ! -s "$a/correction/auto0.csv" ]];then bash run.sh collect17.py round 0;fi
    if [[ ! -s "$a/formal/base/calibration.json" ]];then bash run.sh formal18.py setup;fi
    bash run.sh formal18.py A
    unset P20_CORR
  fi
  test -s "$a/formal/A/complete.json"
  echo "$a.eval" >logs/phase
  if [[ ! -s logs/$a.late.dev ]];then bash dev20.sh "$a" late;fi
  printf '%s\n' "${a}_raw" "${a}_ema" "${a}_A" | xargs -n1 -P3 bash -c 'CUDA_VISIBLE_DEVICES="" bash run.sh eval20.py "$0" womd >>"logs/eval_$0_womd.log" 2>&1'
  gpu_wait
  printf '%s\n' "${a}_raw" "${a}_ema" "${a}_A" | xargs -n1 -P2 bash -c 'bash run.sh eval20.py "$0" self >>"logs/eval_$0_self.log" 2>&1'
  date -Is >logs/$a.eval.done
done
if [[ ! -s logs/H.late.dev ]];then bash dev20.sh H late;fi
bash run.sh analysis20.py
bash run.sh statistics20.py
date -Is >logs/results.ok
