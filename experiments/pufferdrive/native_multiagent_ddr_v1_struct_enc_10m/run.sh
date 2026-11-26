#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run_dir="$(pwd)"
exec 8>logs/experiment.lock
flock -n 8 || { echo "A structured training run is already active"; exit 75; }
exec >>logs/console.log 2>&1
../ppr_v1/ppr-python "$run_dir/train.py"
../ppr_v1/ppr-python "$run_dir/struct_results.py"
