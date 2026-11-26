#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run_dir="$(pwd)"
mkdir -p logs/extension
exec 8>logs/experiment.lock
flock -n 8 || { echo 'The native DDR experiment is already active'; exit 75; }
../ppr_v1/ppr-python "$run_dir/train_dense.py" --stop-at 10000000 >>logs/extension/console.log 2>&1
../ppr_v1/ppr-python "$run_dir/finish_10m.py" >>logs/extension/results.log 2>&1
