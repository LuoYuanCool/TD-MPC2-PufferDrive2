#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/dev.lock
flock -n 9
trap 'echo "DEV_EXIT $? $(date -Is)"' EXIT
for k in 10000 20000 30000 40000 50000;do
    for a in B1 B0 C0 C1;do
        if [[ $a == C* && $k == 10000 ]];then continue;fi
        while ! test -s "$a/pilot_01/common/checkpoints/step-000$k.pt";do sleep 8;done
        bash run.sh locate.py "$a" "$k"
    done
done
date -Is >logs/dev.done
