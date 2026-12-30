#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for arm in E F G H I J; do
    if [[ $arm != E ]];then
        for seed in 909 910 911;do
            until test -s "$arm$seed/done.json";do sleep 20; done
        done
    fi
    echo "$(date -Is) $arm"
    pids=()
    for seed in 909 910 911;do
        bash run.sh hold10.py "$arm$seed" &
        pids+=("$!")
    done
    for p in "${pids[@]}";do wait "$p";done
done
echo "$(date -Is) holdout done"
