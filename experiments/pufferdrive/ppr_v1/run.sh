#!/usr/bin/env bash
set -eu -o pipefail
cd -- "$(dirname -- "$0")"
exec 9>logs/pipeline.lock
flock -n 9 || { echo 'PPR-v1 is already running'; exit 1; }
if [[ ! -f offline/manifest.json ]]; then
    while tmux has-session -t ppr_v1_offline 2>/dev/null; do sleep 3; done
    ./ppr-python collect_offline.py >>logs/collection.log 2>&1
fi
./ppr-python train_ppr.py >>logs/console.log 2>&1
./ppr-python probes.py >>logs/probes.log 2>&1
./ppr-python results.py >>logs/probes.log 2>&1
