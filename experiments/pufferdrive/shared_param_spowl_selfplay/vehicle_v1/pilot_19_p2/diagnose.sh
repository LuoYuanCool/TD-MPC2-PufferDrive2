#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/diagnose.lock
flock -n 9
trap 'echo "DIAG_EXIT $? $(date -Is)"' EXIT
onfile(){
    while ! test -s "$1";do sleep 15;done
}
diagnose(){
    local a=$1 k=$2
    if ! test -s "diag/$a/${k}_own.csv";then
        bash run.sh branch.py "$a" "$k" diag
        bash run.sh diag19.py "$a" "$k" own
    fi
    if ! test -s "diag/$a/${k}_objective.csv";then
        bash cmd.sh B1 objective.py "$a" "$k"
    fi
}
for k in 20000 50000;do
    for a in H B1 B0 C0 C1;do
        onfile "dev/$a/$k.json"
        diagnose "$a" "$k"
    done
done
onfile selection.json
for a in H $(python3 -c 'import json;print(*json.load(open("selection.json"))["full"])');do
    for k in 100000 120000 200000 $(seq 250000 10000 350000);do
        p=$(python3 -B -c "from locate import find;print(find('$a',$k))")
        onfile "$p"
        if ! test -s "dev/$a/$k.json";then bash run.sh locate.py "$a" "$k";fi
        if [[ $k == 300000 || $k == 350000 ]]; then diagnose "$a" "$k";fi
    done
done
date -Is >logs/diag.done
