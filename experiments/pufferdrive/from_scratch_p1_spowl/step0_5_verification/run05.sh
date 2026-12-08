#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/from_scratch_p1_spowl_cache/inductor
export TRITON_CACHE_DIR=/tmp/from_scratch_p1_spowl_cache/triton
export TMPDIR=/tmp/from_scratch_p1_spowl_cache/tmp
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-bb5138c2-a687-fffd-5731-2e707d1cfd97
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TORCHINDUCTOR_COMPILE_THREADS=2
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"
exec 9>/tmp/from_scratch_p1_spowl_cache/gpu-bb5138c2.lock
flock -x 9
exec /home/liangshuang/tdmpc2/.venv/bin/python -u "$@"
