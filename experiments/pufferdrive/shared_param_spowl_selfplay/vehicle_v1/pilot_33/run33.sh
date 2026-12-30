#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
exec 9>job/run.lock
flock -n 9 || exit 64
echo $$ > job/run.pid
id=$(cat job/run_id)
test "$id" = 'P33-20261229-seed1' && test -s job/proof/zero.json && test -s job/packet/0.json && test -s job/proof/iface.json || exit 66
export CUDA_VISIBLE_DEVICES=$(cat job/gpu)
tries=0
while [[ ! -f job/STOP && ! -s job/proof/final.json ]]; do
 mode=resume
 if ! test -s job/ck/latest.json; then
    test ! -f job/proof/first.json && test ! -f job/ck/full_1.pt || exit 67
    mode=scratch
 fi
 echo "$(date -Is) $id $mode"
 sha256sum *.py *.sh P33/pilot_*/*.py >"job/proof/source-$(date +%s).sha256"
 set +e
 bash cmd33.sh train33.py "$mode" "$id" >>job/logs/train.log 2>&1
 rc=$?
 set -e
 echo "$(date -Is) $rc" >> job/logs/exit.log
 test ! -f job/STOP || exit 0
 test ! -s job/proof/final.json || break
 tries=$((tries+1))
 if [[ $tries -gt 2 ]] || ! tail -24 job/logs/train.log | grep -Eqi 'OutOfMemoryError|out of memory|Interrupted system call|Resource temporarily unavailable|temporary failure|Input/output error'; then exit 72; fi
 sleep 75
done
echo "$(date -Is) finished"
