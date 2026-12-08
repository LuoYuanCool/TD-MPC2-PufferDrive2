#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cache_root="$(mktemp -d /tmp/from_scratch_p1_spowl_step0_cache.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor"
export TRITON_CACHE_DIR="$cache_root/triton"
export TMPDIR="$cache_root/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-bb5138c2-a687-fffd-5731-2e707d1cfd97
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TORCHINDUCTOR_COMPILE_THREADS=2
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"
py=/home/liangshuang/tdmpc2/.venv/bin/python
"$py" -u "$@"
