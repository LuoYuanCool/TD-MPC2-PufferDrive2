#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/pipeline.lock
flock 9
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TORCHINDUCTOR_COMPILE_THREADS=2
py=/home/liangshuang/tdmpc2/.venv/bin/python
test -s confirm_512_manifest.json
wait_for_devices(){
    mapfile -t gpus < <("$py" available_devices.py)
    if (( ${#gpus[@]} == 0 )); then
        echo "$(date -Is) Waiting for CUDA driver recovery" >>logs/recovery.log
    fi
    while (( ${#gpus[@]} == 0 )); do
        sleep 120
        mapfile -t gpus < <("$py" available_devices.py)
    done
    echo "$(date -Is) Available devices: ${gpus[*]}" >>logs/recovery.log
}
wait_for_devices
run_phase(){
    phase="$1"
    wait_for_devices
    local -a pids=()
    local workers=$((2*${#gpus[@]}))
    for ((w=0; w<workers; w++)); do
        CUDA_VISIBLE_DEVICES="${gpus[w%${#gpus[@]}]}" "$py" evaluate6.py "$phase" "$w" "$workers" >>"logs/${phase}_$w.log" 2>&1 &
        pids+=("$!")
    done
    local rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    return "$rc"
}
if [[ ! -f results/alignment_scales.json ]]; then CUDA_VISIBLE_DEVICES="${gpus[0]}" "$py" scales.py >logs/scales.log 2>&1; fi
if [[ ! -f results/stage5_pairs.json ]]; then "$py" analysis6.py previous; fi
if [[ ! -f configs/frozen_best.json ]]; then run_phase dev; "$py" analysis6.py dev; fi
for cohort in history confirm; do
    if [[ ! -f results/${cohort}_summary.json ]]; then run_phase "$cohort"; "$py" analysis6.py "$cohort"; fi
done
if [[ ! -s results/confirm_primary_holm.json ]]; then "$py" analysis6.py confirm; fi
"$py" report6.py

