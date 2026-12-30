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
sha256sum *.py *.sh P30/pilot_*/*.py P30/pilot_*/configs/*.json >job/proof/code-$(date +%s).sha256
mode=${1:?explicit scratch or resume}; id=${2:?run_id}
[[ "$id" == "$(cat job/run_id)" ]] || exit 72
[[ "$mode" == scratch || "$mode" == resume ]] || exit 73
if [[ "$mode" == scratch ]]; then test ! -e job/ck/latest.json && test ! -e job/ck/full_1.pt || exit 74; fi
test -s job/proof/numerical.json && test -s job/proof/preflight.json || exit 75
attempt=0
while [[ ! -f job/STOP && ! -f job/proof/final.json ]]; do
  stamp=$(date +%s)
  echo "TRAIN pid $$, entry $stamp"
  set +e
  bash cmd30.sh train30.py "$mode" "$id" >>job/logs/train.log 2>&1
  rc=$?
  set -e
  echo "$(date -Is) training $rc" >>job/logs/exit.log
  if [[ $rc == 0 ]]; then break; fi
  attempt=$((attempt+1))
  if [[ $attempt -gt 2 || ! -s job/ck/latest.json ]] || ! tail -12 job/logs/train.log | grep -Eq 'CUDA out of memory|OutOfMemoryError|Interrupted system call|Resource temporarily unavailable'; then exit "$rc";fi
  mode=resume; sleep 120
done
if [[ -s job/proof/final.json ]]; then
    bash cmd30.sh clock30.py --check job/logs/committed.csv --budget job/logs/packets.csv --final >job/proof/clock_result.txt
fi
