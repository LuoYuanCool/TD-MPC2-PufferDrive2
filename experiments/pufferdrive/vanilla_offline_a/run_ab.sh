#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root_dir="$(pwd)"
runner="$root_dir/../ppr_v1/ppr-python"
exec 9>logs/experiment.lock
flock -n 9 || exit 75
while tmux has-session -t '=ppr_light_a' 2>/dev/null; do sleep 2; done
if [[ ! -e summary.json ]]; then
    "$runner" "$root_dir/probe_joint.py" >>logs/probes.log 2>&1
    "$runner" "$root_dir/train_offline.py" >>logs/training.log 2>&1
    "$runner" "$root_dir/probe_joint.py" --final >>logs/probes.log 2>&1
    "$runner" "$root_dir/finish_a.py" >>logs/summary.log 2>&1
fi
cd -- ../native_multiagent_ddr_v1
exec bash run_b.sh

