#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root_dir="$(pwd)"
runner="$root_dir/../ppr_v1/ppr-python"
[[ -s "$root_dir/../vanilla_offline_a/summary.json" ]]
exec 8>logs/experiment.lock
flock -n 8 || exit 75
if [[ ! -s logs/smoke.json ]]; then "$runner" "$root_dir/smoke.py" >>logs/smoke.log 2>&1; fi
"$runner" "$root_dir/train_dense.py" >>logs/console.log 2>&1
"$runner" "$root_dir/finish_b.py" >>logs/summary.log 2>&1

