#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=/home/liangshuang/tdmpc2/tdmpc2:/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OMP_THREAD_LIMIT=2 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.mpl" MPLBACKEND=Agg TORCHINDUCTOR_CACHE_DIR="$PWD/.cache" TRITON_CACHE_DIR="$PWD/.cache"
if [[ ! -e resources ]]; then ln -s /home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/resources resources; fi
exec 9>run.lock
flock -n 9 || exit 2
exec ionice -c 3 nice -n 15 /usr/bin/time -a -o resources.log -f "%C %e s %U user %S sys %M KiB" /home/liangshuang/tdmpc2/.venv/bin/python -B -u run.py "$@"
