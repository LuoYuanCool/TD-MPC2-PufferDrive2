#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/advance.lock
flock -n 9
trap 'echo "ADVANCE_EXIT $? $(date -Is)"' EXIT
while ! test -s logs/dev.done || ! test -s logs/C.done || ! grep -q B0_READY logs/early.log;do sleep 15;done
bash cmd.sh B1 validate.py cfirst
for a in B0 B1 C0 C1;do bash run.sh verify_stage.py "$a" 50000;done
bash run.sh choose.py
stage(){
    local d=$1 k=$2 f=$3
    shift 3
    if ! test -s "$a/$d/logs/complete.json";then
        echo "BEGIN $(date -Is) $a $d"
        bash cmd.sh "$a" "$a/$f" "$@" >>"logs/${a}_long.log" 2>&1
    fi
    test -s "$a/$d/logs/complete.json"
    bash run.sh verify_stage.py "$a" "$k"
    echo "END $(date -Is) $a $d"
}
for a in $(python3 -c 'import json; print(*json.load(open("selection.json"))["full"])');do
    stage pilot_01/common 100000 pilot_01/train.py --group common
    stage pilot_01/D 300000 pilot_01/train.py --group D
    stage pilot_02_mppi/T1 310000 pilot_02_mppi/train02.py --group T1 --end 310000
    stage pilot_03_actor/R0 330000 pilot_03_actor/train03.py --group R0
    stage pilot_05_ego/R0-LR 350000 pilot_05_ego/train05.py
    if ! test -s "$a/pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt";then
        bash cmd.sh "$a" export17.py
    fi
    date -Is >"logs/$a.complete"
done
date -Is >logs/full.done
