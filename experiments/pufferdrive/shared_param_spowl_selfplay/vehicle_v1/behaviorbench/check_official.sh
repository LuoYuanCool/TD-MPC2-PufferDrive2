#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
B=$PWD
A=$(readlink -f storage)
pid=$(cat "$A/logs/official.pid")
until [[ -f "$A/official/verified.json" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then echo 'Preparation stopped'; exit 1; fi
    sleep 15
done
./bb.sh "$B/parity.py"
until [[ -f "$A/results/official/pilot29/summary.json" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then echo 'Run stopped'; exit 1; fi
    sleep 15
done
./bb.sh "$B/parity.py" --compare
