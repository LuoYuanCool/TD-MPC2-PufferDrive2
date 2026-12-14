#!/usr/bin/env bash
# Independent readers. A completed checkpoint, not a wall-clock ETA, triggers each analysis.
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>logs/studies.lock
flock -n 9
exec >>logs/studies.log 2>&1
export CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai
waitfile() { until [[ -s "$1" ]]; do sleep 30; done; }
runstudy() {
    local tag=$1
    shift
    if [[ ! -s logs/"$tag".done ]]; then
        date "+%F %T start $tag"
        if nice -n 10 ./run.sh "$@" >> "logs/$tag.log" 2>&1 ; then
            date "+%F %T" > "logs/$tag.done"
            date "+%F %T done $tag"
        else
            date "+%F %T FAILED $tag"
            return 1
        fi
    fi
}
for g in A B C D; do
    waitfile "$g/evaluations/200000/default_actor.json"
    waitfile "artifacts/$g/evaluations/200000/first_life.npz"
    runstudy "mech_init_$g" mechanisms.py --group "$g" --step 200000
    waitfile "$g/logs/complete.json"
    runstudy "mech_final_$g" mechanisms.py --group "$g" --step 300000
    if [[ "$g" == D ]]; then
        ( runstudy driving driving_report.py && runstudy mech_stats mechanisms.py --report && runstudy telemetry telemetry.py ) &
        stats=$!
    fi
    runstudy "native_$g" interventions.py --stage branch --group "$g"
done
runstudy ranking interventions.py --stage ranking
runstudy intervention_stats intervention_stats.py
wait "$stats"
runstudy report report_cv9.py
date '+%F %T C_v9 reports complete'
