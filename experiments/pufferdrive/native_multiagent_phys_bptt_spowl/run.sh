#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>logs/experiment.lock
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=8
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/build/inductor" TORCHDYNAMO_INLINE_INBUILT_NN_MODULES=1 LAZY_LEGACY_OP=0
base_gpu="${PHYS_DIAG_GPU:-0}"
py="$(realpath ../../..)/.venv/bin/python"
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
if [[ ! -s results/unit_tests.json ]]; then
    CUDA_VISIBLE_DEVICES="$base_gpu" "$py" -u test_physics.py >>logs/tests.log 2>&1
fi
CUDA_VISIBLE_DEVICES="$base_gpu" "$py" -u calibrate.py >>logs/calibration.log 2>&1
if [[ ! -s results/paired_gradients.csv ]]; then
    CUDA_VISIBLE_DEVICES="$base_gpu" "$py" -u gradient_gate.py >>logs/gradient-gate.log 2>&1
fi
"$py" -u gate_report.py >>logs/report.log 2>&1
if ! "$py" -c 'import json,sys; sys.exit(not json.load(open("results/gate1_summary.json"))["passed"])'; then
    echo "Gate 1 measured and closed. No 200K continuations authorized."
    exit 0
fi
CUDA_VISIBLE_DEVICES="$base_gpu" "$py" -u continue_training.py smoke >>logs/smoke.log 2>&1
mapfile -t available < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits | awk -F, '$2 < 15 && $3 > 35000 {print $1}')
if [[ "${#available[@]}" -ge 2 ]]; then
    CUDA_VISIBLE_DEVICES="${available[0]}" "$py" -u continue_training.py B0_spowl_cont >>logs/B0.log 2>&1 &
    train_b0=$!
    CUDA_VISIBLE_DEVICES="${available[1]}" "$py" -u continue_training.py B1_phys_bptt >>logs/B1.log 2>&1 &
    train_b1=$!
    rc=0
    wait "$train_b0" || rc=$?
    wait "$train_b1" || rc=$?
    if [[ "$rc" != 0 ]]; then exit "$rc"; fi
else
    CUDA_VISIBLE_DEVICES="$base_gpu" "$py" -u continue_training.py B0_spowl_cont >>logs/B0.log 2>&1
    CUDA_VISIBLE_DEVICES="$base_gpu" "$py" -u continue_training.py B1_phys_bptt >>logs/B1.log 2>&1
fi
for run in SPOWL_10M B0_spowl_cont B1_phys_bptt; do
    for mode in actor_only reward_mppi full_spowl; do
        CUDA_VISIBLE_DEVICES="$base_gpu" "$py" -u evaluate_continuations.py "$run" "$mode" >>logs/evaluation.log 2>&1
    done
done
CUDA_VISIBLE_DEVICES="$base_gpu" "$py" -u evaluate_continuations.py TD_MPC2_10M baseline >>logs/evaluation.log 2>&1
"$py" -u close_gate2.py >>logs/report.log 2>&1
"$py" -u gate_report.py >>logs/report.log 2>&1
