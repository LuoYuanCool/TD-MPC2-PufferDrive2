#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>logs/chain.lock
flock -n 8
until [[ -s eval/D/300000/fixed/S_target/summary.json && -s train_reports/restore.json ]]; do
    if grep -q 'Traceback' logs/frozen-02.log; then echo 'Check frozen phase log'; exit 1; fi
    sleep 15
done
./paired02.sh
