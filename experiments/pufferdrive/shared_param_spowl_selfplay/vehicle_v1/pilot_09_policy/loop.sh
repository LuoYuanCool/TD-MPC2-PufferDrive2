#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
arm=$1
exec >>logs/"$arm".log 2>&1
trap 'code=$?; echo "$(date -Is) exit=$code"' EXIT
for stage in 0 1 2;do
    test -s "$arm/round$((stage+1)).pt" && continue
    if (( stage ));then
        pids=()
        for k in 0 1; do
            if ! test -s "$arm/sample${stage}_$k.pt";then
                bash run.sh refresh09.py "$arm" "$stage" "$k" >"logs/$arm$stage$k.log" 2>&1 &
                pids+=("$!")
            fi
        done
        for pid in "${pids[@]}";do wait "$pid";done
    fi
    bash run.sh advance09.py "$arm" "$stage"
done
bash run.sh sim09.py "$arm" dev "$arm/actor.pt"
bash run.sh sim09.py "$arm" test "$arm/actor.pt"
echo "$(date -Is) complete"
