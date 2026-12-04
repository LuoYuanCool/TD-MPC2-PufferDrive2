#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=GPU-bb5138c2-a687-fffd-5731-2e707d1cfd97 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TORCHINDUCTOR_COMPILE_THREADS=2 PYTHONUNBUFFERED=1
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
py=/home/liangshuang/tdmpc2/.venv/bin/python
for kind in P0 P1; do
    pids=()
    for version in 5 6; do
        "$py" replay_h5.py "$version" "$kind" "$@" >>"logs/replay${version}_$kind.log" 2>&1 &
        pids+=("$!")
    done
    ret=0
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    ((ret==0)) || exit 1
done
