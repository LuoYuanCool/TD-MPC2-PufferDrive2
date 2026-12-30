#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/finish.lock
flock -n 9
trap 'echo "FINAL_EXIT $? $(date -Is)"' EXIT
while ! test -s logs/full.done;do sleep 45;done
a=$(python3 -c 'import json;print(json.load(open("selection.json"))["full"][0])')
if ! test -L pilot_05_ego;then ln -s "$a/pilot_05_ego" pilot_05_ego;fi
test pilot_05_ego -ef "$a/pilot_05_ego"
echo "START $a $(date -Is)"
if ! test -s formal/A/complete.json;then
    if ! test -s correction/cache.pt;then
        printf '%s\n' 0 1 2 3 | xargs -n1 -P4 bash -c 'bash run.sh collect17.py shard "$0" 4 >>"logs/collect_$0.log" 2>&1'
        bash run.sh collect17.py pack
    fi
    if ! test -s correction/warm.pt;then bash run.sh correct17.py warm;fi
    if ! test -s correction/auto0.csv;then bash run.sh collect17.py round 0;fi
    if ! test -s formal/base/calibration.json;then bash run.sh formal18.py setup;fi
    bash run.sh formal18.py A
fi
test -s formal/A/complete.json
date -Is >logs/correct.done
run_traffic(){
    printf '%s\n' P_raw H_raw M_raw P_ema P_A M_ema H_ema H_A | xargs -P "$2" -n1 bash -c 'bash run.sh eval19.py "$1" "$0" >>"logs/eval_$0_$1.log" 2>&1' "$1"
}
run_traffic womd 3 & x=$!
run_traffic self 2 & y=$!
wait "$x";wait "$y"
date -Is >logs/eval.done
