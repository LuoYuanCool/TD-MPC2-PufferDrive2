#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
exec 8>job/queue.lock
flock -n 8 || exit 64
echo $$ > job/queue.pid
export CUDA_VISIBLE_DEVICES=''
while [[ ! -f job/STOP ]];do
 if bash cmd34.sh eval34.py >>job/logs/eval.log 2>&1;then if test -e job/STOP;then break;fi; if bash cmd34.sh finish34.py >>job/logs/eval.log 2>&1; then break;fi;fi
 echo "$(date -Is) evaluation retry";sleep 120
done
