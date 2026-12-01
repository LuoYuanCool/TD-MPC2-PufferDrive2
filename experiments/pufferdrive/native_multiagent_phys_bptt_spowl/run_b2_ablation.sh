#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run=B2_phys_detached
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9
exec >>"$run/run.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" >"$run/exit_code"; exit "$rc"' EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=8
export TORCHINDUCTOR_CACHE_DIR="$(pwd)/build/inductor" TORCHDYNAMO_INLINE_INBUILT_NN_MODULES=1 LAZY_LEGACY_OP=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
py="$(realpath ../../..)/.venv/bin/python"
"$py" -u continuation_diagnostics.py
idle_cards() {
    nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits |
        awk -F, '$2 <= 10 && $3 >= 35000 {gsub(/[[:space:]]/,"",$1);print $1}'
}
if [[ ! -s "$run/logs/complete.json" || ! -s "$run/evaluations/full_spowl/step-10200000.json" ]]; then
    selected="${B2_SHARED_GPU:-}"
    if [[ -n "$selected" ]]; then
        free="$(nvidia-smi -i "$selected" --query-gpu=memory.free --format=csv,noheader,nounits)"
        if (( free < 20000 )); then
            echo "GPU $selected has only $free MiB free."
            exit 1
        fi
        echo "GPU $selected sharing authorized, $free MiB free at launch."
    else
        echo "Waiting for idle GPU (two samples at <=10% compute, at least 35 GB free)."
    fi
    while [[ -z "$selected" ]]; do
        mapfile -t candidates < <(idle_cards)
        if [[ "${#candidates[@]}" -gt 0 ]]; then
            sleep 5
            second="$(idle_cards)"
            for card in "${candidates[@]}"; do
                if grep -Fxq -- "$card" <<<"$second"; then
                    selected="$card"
                    break
                fi
            done
        fi
        if [[ -z "$selected" ]]; then sleep 120; fi
    done
    export CUDA_VISIBLE_DEVICES="$selected"
    printf 'GPU %s selected at %s\n' "$selected" "$(date --iso-8601=seconds)"
    if [[ ! -s results/temporal_gradient_ablation.json ]]; then "$py" -u temporal_ablation.py; fi
    "$py" -u continue_training.py "$run"
    for mode in actor_only reward_mppi full_spowl; do
        "$py" -u evaluate_continuations.py "$run" "$mode"
    done
fi
"$py" -u continuation_diagnostics.py
"$py" -u paired_b012.py
