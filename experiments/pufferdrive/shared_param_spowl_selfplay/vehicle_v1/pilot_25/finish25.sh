#!/bin/bash
# Confirmation cannot start before BOTH arms have exited at 140k and fixed evidence is present.
set -euo pipefail
cd "$(dirname "$0")"
exec 8>logs/finish.lock
flock -n 8
for a in P25A P25B;do
  until grep -q 'EXIT_BOUNDARY 140000' "$a"/logs/run.log &&
        test -s "$a"/evidence/eval_end.json &&
        test -s "$a"/audit/140000.json &&
        test -s "$a"/evidence/follow_end.json &&
        test -s "$a"/evidence/weights_end.json;do
    test ! -e "$a"/evidence/stop.json
    sleep 20
  done
  echo "$a reached final state" "$(date -Is)"
done
for a in P25A P25B;do
  if [[ ! -s "$a"/evidence/confirm_end.json ]];then
    CUDA_VISIBLE_DEVICES='' bash cmd25.sh "$a" confirm25.py
  fi
done
echo CONFIRM_DONE "$(date -Is)"
