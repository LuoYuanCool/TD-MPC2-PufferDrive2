#!/usr/bin/env bash
# One-off handoff. Only the original queue shell waits, its A trainer is untouched.
set -euo pipefail
cd -- "$(dirname -- "$0")/../pilot_11"
unit=pilot11-paired-s1
root=runs/s1
out=$root/A
parent=$(systemctl --user show -p MainPID --value "$unit")
[[ $(ps -p "$parent" -o args=) == "/bin/bash $PWD/batch11.sh 1" ]]
child=$(pgrep -P "$parent" -f 'python -B -u train11.py --group A --seed 1$')
[[ $(systemctl --user show -p MainPID --value pilot11-replications) -gt 0 ]]
sha256sum -c runs/sources.sha256
echo "$(date -Is) holding scheduler $parent, awaiting A process $child"
kill -STOP "$parent"
while [[ ! -s "$out/logs/complete.json" ]]; do
    if [[ $(ps -p "$child" -o stat=) == Z* ]]; then
        echo 'A exited before writing completion. Inspect runs/s1.log.' >&2
        exit 1
    fi
    sleep 10
done
while [[ $(ps -p "$child" -o stat=) != Z* ]]; do sleep 2; done
echo "$(date -Is) A complete, original evaluation sequence"
test -f "$out/logs/complete.json"
for k in 50000 100000 150000 200000 250000 300000; do
    ck=$(printf '%s/checkpoints/step-%08d.pt' "$out" "$k")
    if [[ ! -f "$out/eval/$k/dev.csv" ]]; then
        ./run.sh eval11.py "$ck" dev
    fi
    if (( k % 100000 == 0 )) && [[ ! -f "$out/eval/$k/diag.json" ]]; then
        ./run.sh diag11.py "$ck"
    fi
done
for split in self test replication; do
    if [[ ! -f "$out/eval/300000/$split.csv" ]]; then
        ./run.sh eval11.py "$ck" "$split"
    fi
done
./run.sh summary11.py "$root"
./run.sh metrics11.py "$root"
# Both units are still waiting. Release only Pilot11 after all scores have been written.
[[ $(systemctl --user show -p MainPID --value "$unit") == "$parent" ]]
[[ $(ps -p "$parent" -o stat=) == T* ]]
systemctl --user stop pilot11-replications
systemctl --user stop "$unit"
test ! -e runs/s1/B
date -Is > ../pilot_12/runs/pilot11-A-evaluated
echo "$(date -Is) A evaluated, Pilot11 paused"
