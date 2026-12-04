#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE PYTHONUNBUFFERED=1
py="/home/liangshuang/tdmpc2/.venv/bin/python"
if [[ ! -f cache/assets.json ]]; then "$py" protocol.py >>logs/assets.log 2>&1; fi
if [[ ! -f cache/engineering.json ]]; then "$py" engineering.py >>logs/engineering.log 2>&1; fi
if [[ ! -f cache/open_components.json ]]; then "$py" open_plan.py >>logs/plan.log 2>&1; fi
if [[ ! -f cache/virtual_configs.json ]]; then "$py" closed_grad.py >>logs/grad.log 2>&1; fi
if [[ ! -f results/step4_5_0_preflight.json ]]; then
  if [[ ! -f cache/native_a_00.json ]]; then CUDA_VISIBLE_DEVICES=0 "$py" native45.py a 0 >>logs/pilot_a.log 2>&1 & pid_a=$!; fi
  if [[ ! -f cache/native_b_00.json ]]; then CUDA_VISIBLE_DEVICES=1 "$py" native45.py b 0 >>logs/pilot_b.log 2>&1 & pid_b=$!; fi
  if [[ -v pid_a ]]; then wait "$pid_a"; fi
  if [[ -v pid_b ]]; then wait "$pid_b"; fi
  "$py" after_pilot.py
fi
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((i%2)) "$py" native45.py a "$((i+1))" "$((i+5))" >>"logs/native_a_$i.log" 2>&1 & pids+=("$!")
  CUDA_VISIBLE_DEVICES=$(((i+1)%2)) "$py" native45.py b "$((i+1))" "$((i+5))" >>"logs/native_b_$i.log" 2>&1 & pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"

