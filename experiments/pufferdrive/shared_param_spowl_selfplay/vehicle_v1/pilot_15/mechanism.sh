#!/usr/bin/env bash
set -eu
for name in I909 I910 I911; do
    pids=()
    armindex=0
    for arm in B C D E; do
        ./run.sh learn15.py "$name" "$arm" >logs/"$name"_learn_"$arm" 2>&1 &
        pids[$armindex]=$!
        armindex=$((armindex+1))
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
done
