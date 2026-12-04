#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root="$(pwd)"
test -s stage2_probes.json
exec 8>training-sequence.lock
flock -n 8 || exit 75
for spec in "p1 native_multiagent_ppo_ddr_v1_nolstm_10m" "p2 native_multiagent_ppo_ddr_v1_flatmlp_10m"; do
  read -r variant name <<< "$spec"
  dest="$root/../$name"
  "$root/run.sh" "$dest/train.py" >>"$dest/logs/console.log" 2>&1
  "$root/run.sh" "$root/ablation_results.py" "$variant" >>"$dest/logs/results.log" 2>&1
done
"$root/run.sh" "$root/ablation_results.py" joint
