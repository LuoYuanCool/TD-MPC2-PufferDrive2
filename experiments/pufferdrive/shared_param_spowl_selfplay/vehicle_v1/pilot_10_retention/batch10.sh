#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
task=$1; shift
pids=()
for arm in "$@";do
    for seed in 909 910 911;do
        (echo "$(date -Is) start $arm$seed"; bash run.sh "$task" "$arm" "$seed"; echo "$(date -Is) complete $arm$seed") >"logs/$arm$seed.log" 2>&1 &
        pids+=("$!")
    done
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
exit "$failed"
