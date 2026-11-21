#!/usr/bin/env bash
set -euo pipefail

base=$(cd -- "$(dirname -- "$0")" && pwd)
repository=$(cd -- "$base/../../.." && pwd)
seed=${1:-1}
output="$base/h3-10000000-steps"
export PUFFERDRIVE_DRIVING_EXPERIMENT=1
export OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
mkdir -p "$output/logs"
exec > >(tee -a "$output/logs/workflow.log") 2>&1

date --iso-8601=seconds
bash "$base/run.sh" h3 10000000 "$seed"
"$repository/.venv/bin/python" "$base/finalize_online.py" --output "$output" --seed "$seed"
date --iso-8601=seconds
