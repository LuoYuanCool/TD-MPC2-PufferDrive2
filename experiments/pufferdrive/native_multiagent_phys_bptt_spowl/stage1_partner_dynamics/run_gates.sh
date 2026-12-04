#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
project="$(git rev-parse --show-toplevel)"
py="$project/.venv/bin/python"
consolidate() {
  local log
  for log in gate1_1_import_retry gate1_1 prepare probe_history track_dropout gate1_2 gate1_3_graph gate1_3_offline gate1_3_native gate1_3_factorial report delivery; do
    if test -f "logs/$log.log"; then
      printf '\n%s\n' "[$log]"
      cat "logs/$log.log"
    fi
  done >logs/run.log
}
trap consolidate EXIT
case "${1:-stage13}" in
  stage11) "$py" -u gate11.py >logs/gate1_1.log 2>&1 ;;
  stage12)
    "$py" -u prepare_data.py >logs/prepare.log 2>&1
    "$py" -u train_offline.py >logs/gate1_2.log 2>&1
    ;;
  stage13)
    "$py" -u gradient_checks.py graph >logs/gate1_3_graph.log 2>&1
    "$py" -u evaluate_offline.py >logs/gate1_3_offline.log 2>&1
    "$py" -u native_gate.py >logs/gate1_3_native.log 2>&1
    "$py" -u gradient_checks.py factorial >logs/gate1_3_factorial.log 2>&1
    "$py" -u report_stage1.py >logs/report.log 2>&1
    "$py" -u verify_delivery.py >logs/delivery.log 2>&1
    ;;
  *) exit 2 ;;
esac
