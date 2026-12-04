#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
project="$(git rev-parse --show-toplevel)"
py="$project/.venv/bin/python"
workers="${STEP4_WORKER_COUNT:-8}"
run_workers() {
  local phase="$1"
  local i rc=0
  local -a pids
  for ((i=0; i<workers; i++)); do
    CUDA_VISIBLE_DEVICES="$((i%2))" "$py" -u branches4.py "$phase" --worker "$i" --workers "$workers" >>"logs/${phase}_worker_$i.log" 2>&1 &
    pids+=("$!")
  done
  for i in "${pids[@]}"; do
    wait "$i" || rc=1
  done
  return "$rc"
}
write_log() {
  local source
  for source in logs/step4_0.log logs/step4_1*.log logs/dev80*.log logs/holdout*.log logs/report.log logs/verify.log; do
    if test -f "$source"; then
      printf '\n%s\n' "[$source]"
      cat "$source"
    fi
  done >logs/run.log
}
trap write_log EXIT
"$py" -u merge41.py >logs/step4_1_merge.log 2>&1
if ! test -f data/dev80/plan.json; then
  CUDA_VISIBLE_DEVICES=0 "$py" -u plans4.py dev80 >logs/dev80_plan.log 2>&1
fi
if ! test -f configs/frozen_step4_gates.json; then
  run_workers dev80
  "$py" -u statistics4.py dev80 >logs/dev80_stat.log 2>&1
fi
if ! test -f data/holdout/plan.json; then
  CUDA_VISIBLE_DEVICES=0 "$py" -u plans4.py holdout >logs/holdout_plan.log 2>&1
fi
if ! test -f results/step4_4_decision.json; then
  run_workers holdout
  "$py" -u statistics4.py holdout >>logs/holdout_stat.log 2>&1
fi
"$py" -u report4.py >logs/report.log 2>&1
"$py" -u verify4.py >logs/verify.log 2>&1
