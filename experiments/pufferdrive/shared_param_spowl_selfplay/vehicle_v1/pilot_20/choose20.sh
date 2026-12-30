#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source gate.sh
exec 9>logs/run.lock
flock -n 9
trap 'echo "SELECT_EXIT $? $(date -Is)"' EXIT
echo selection >logs/phase
for a in H D C B A;do
    if [[ ! -s logs/$a.early.dev ]];then bash dev20.sh "$a" early >>logs/$a.eval.log 2>&1;fi
    for k in 20000 30000 40000 50000;do
        if [[ ! -s diag/$a/${k}_confirm_50000_conditional.pt ]];then
            gpu_wait
            bash cmd.sh D objective20.py "$a" "$k"
        fi
    done
done
bash run.sh select20.py
date -Is >logs/selected.ok
