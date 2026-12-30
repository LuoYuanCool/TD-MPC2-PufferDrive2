#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
exec 8>job/serial.lock
flock -n 8 || exit 64
echo $$ > job/serial.pid
trap 'echo "$(date -Is) exit $?" >> job/serial.log' EXIT
export CUDA_VISIBLE_DEVICES=0
for a in D B; do
  export ARM=$a
  j=job/$a
  test ! -e job/STOP && test ! -e "$j/STOP" || exit 0
  if ! test -s "$j/ck/latest.json"; then
    test -s "$j/proof/zero.json" && test -s "$j/packet/0.json" || exit 71
    bash cmd31.sh train31.py prepare >>"$j/logs/prepare.log" 2>&1
  fi
done
if ! test -f job/matched.json; then python3 -B match31.py; fi
for a in D B; do
  export ARM=$a
  j=job/$a
  tries=0
  while [[ ! -f job/STOP && ! -f "$j/STOP" && ! -s "$j/proof/final.json" ]]; do
    rid=$(cat "$j/run_id")
    echo "$(date -Is) $rid resume from $(cut -c1-90 "$j/ck/latest.json")"
    sha256sum *.py *.sh P31$a/pilot_*/*.py P31$a/pilot_*/configs/experiment.json >"$j/proof/code-$(date +%s).sha256"
    set +e
    bash cmd31.sh train31.py resume "$rid" >>"$j/logs/train.log" 2>&1
    rc=$?
    set -e
    echo "$(date -Is) $rid $rc" >>"$j/logs/exit.log"
    if [[ -f "$j/STOP" || -f job/STOP ]];then exit 0; fi
    if [[ "$rc" == 0 && -s "$j/proof/final.json" ]];then break; fi
    tries=$((tries+1))
    if [[ $tries -gt 2 ]] || ! tail -22 "$j/logs/train.log" | grep -Eqi 'out of memory|OutOfMemoryError|Interrupted system call|Resource temporarily unavailable|temporary failure|Input/output error'; then exit 72;fi
    sleep 90
  done
  [[ -s "$j/proof/final.json" ]] || exit 0
  echo "$(date -Is) $a complete"
done
echo "$(date -Is) D B trained"
