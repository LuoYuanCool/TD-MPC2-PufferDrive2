#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
exec 9>job/warm.lock
flock -n 9 || exit 64
export CUDA_VISIBLE_DEVICES=0
for a in D B; do
 export ARM=$a
 j=job/$a
 test ! -e job/STOP && test ! -e "$j/STOP" || exit 0
 if ! test -f "$j/proof/zero.json"; then
    bash cmd31.sh warm31.py scratch "$(cat "$j/run_id")" >> "$j/logs/warm.log" 2>&1
 fi
 if ! test -f "$j/packet/0.json"; then
    CUDA_VISIBLE_DEVICES='' bash cmd31.sh packet30.py 0 >> "$j/logs/sample.log" 2>&1 &
 fi
done
wait
