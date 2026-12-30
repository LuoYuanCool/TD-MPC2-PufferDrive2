#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
test -s job/init/ready.json
test -s job/init/tech.json
test ! -e job/STOP
exec 7>job/launch.lock
flock -n 7
for arm in "${@:-A B}";do
 for k in $arm;do
  [[ "$k" = A || "$k" = B ]]
  if [[ -e job/$k/128/done.json ]] || ! flock -n job/$k/run.lock true;then echo "$k already done or active"; continue; fi
  stamp=$(date +%Y%m%dT%H%M%S)
  log="job/logs/$k.$stamp.log"
  nohup setsid env WORKERS=8 CUBLAS_WORKSPACE_CONFIG=:4096:8 bash cmd.sh train27.py "$k" 7>&- >"$log" 2>&1 </dev/null &
  echo "$! $log" | tee "job/$k/process"
 done
done
