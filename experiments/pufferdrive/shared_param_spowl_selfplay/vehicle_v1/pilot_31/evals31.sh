#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
exec 7>job/evals.lock
flock -n 7 || exit 64
echo $$ > job/eval_pid
export CUDA_VISIBLE_DEVICES=''
for a in D B;do
  export ARM=$a
  while [[ ! -f job/STOP && ! -f job/$a/STOP ]];do
    if bash cmd31.sh eval31.py >> job/$a/logs/eval.log 2>&1;then break;fi
    echo "$(date -Is) $a evaluation retry";sleep 120
  done
  [[ ! -f job/STOP && ! -f job/$a/STOP ]] || exit 0
done
python3 -B allcar31.py eval_all >job/report.tmp
mv job/report.tmp job/report.json
