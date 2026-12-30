#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
exec 7>job/terminal.lock
flock -n 7 || exit 64
echo $$ >job/terminal.pid
while [[ ! -s job/proof/final.json ]]; do
    [[ ! -e job/STOP ]] || exit 70
    sleep 75
done
test ! -e job/STOP
export CUDA_VISIBLE_DEVICES=
bash cmd30.sh last_follow30.py
bash cmd30.sh clock30.py --check job/logs/committed.csv --budget job/logs/packets.csv --final
while ! test -f job/eval/diagnostic_350000_ema.json || ! test -f job/eval/self_replication_350000_ema.json; do
    test ! -e job/STOP
    sleep 60
done
bash cmd30.sh pack30.py final
