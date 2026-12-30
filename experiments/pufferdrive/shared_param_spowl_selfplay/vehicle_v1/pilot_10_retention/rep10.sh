#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export P10_REPLICATION=1
if ! test -s replication/identity.json; then bash run.sh hold10.py freeze;fi
echo "$(date -Is) manifest fixed"
bash run.sh angles10.py &
bearing=$!
bash run.sh hold10.py A &
base=$!
for arm in E F G H I J K; do
    if [[ $arm != E ]];then
        for seed in 909 910 911;do
            until test -s "$arm$seed/done.json";do sleep 10; done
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
wait "$bearing"; wait "$base"
echo "$(date -Is) replication done"
