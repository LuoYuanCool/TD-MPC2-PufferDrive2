#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
test -s correction/round9.pt
test -s correction/auto9.csv
exec 9>eval.lock
flock -n 9
if ! test -s eval/rosters/manifest.json; then bash run.sh cohorts17.py; fi
date -Is
# One native traffic mode per process. A process never switches encoders.
run_traffic() {
    local mode=$1 parallel=$2
    printf '%s\n' D ema warm old350 I909 I910 I911 | xargs -P "$parallel" -n 1 bash -c '
        bash run.sh eval17.py "$0" "$1" >"logs/eval_$0_$1.log" 2>&1
    ' "$mode"
}
run_traffic womd 3 &
pid_w=$!
run_traffic self 2 &
pid_s=$!
status=0
wait "$pid_w" || status=1
wait "$pid_s" || status=1
test "$status" -eq 0
bash run.sh paired17.py
date -Is
echo 'Finished Pilot17 paired evaluation'
