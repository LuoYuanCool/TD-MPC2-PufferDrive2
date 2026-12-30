#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
exec 8>job/supervise.lock
flock -n 8 || exit 64
echo $$ >job/supervisor.pid
test ! -e job/STOP || exit 70
test ! -e job/proof/final.json || exit 0
test -s job/ck/zero.pt && test -s job/proof/zero.json || exit 71
date -Is
sha256sum *.py *.sh P29/pilot_*/*.py P29/pilot_*/configs/*.json >job/proof/code-$(date +%s).sha256
attempt=0
while [[ ! -f job/STOP && ! -f job/proof/final.json ]]; do
  stamp=$(date +%s)
  echo "TRAIN pid $$, entry $stamp"
  set +e
  bash cmd29.sh train29.py >>job/logs/train.log 2>&1
  rc=$?
  set -e
  echo "$(date -Is) training $rc" >>job/logs/exit.log
  if [[ $rc == 0 ]]; then break; fi
  attempt=$((attempt+1))
  if [[ $attempt -gt 2 || ! -s job/ck/latest.json ]] || ! tail -12 job/logs/train.log | grep -Eq 'CUDA out of memory|OutOfMemoryError|Interrupted system call|Resource temporarily unavailable'; then exit "$rc";fi
  sleep 120
done
if [[ -s job/proof/final.json ]]; then
    bash cmd29.sh clock29.py --check job/logs/committed.csv >job/proof/clock_result.txt
fi
