#!/usr/bin/env bash
set -euo pipefail

base=$(cd -- "$(dirname -- "$0")" && pwd)
repository=$(cd -- "$base/../../.." && pwd)
seed=${1:-1}
pure="$base/h3-10000000-steps"
output="$base/h3-10000000-steps-expert-init"
drive=${PUFFERDRIVE_REPO:-/home/liangshuang/pufferdrive/PufferDrive}
python="$repository/.venv/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 TZ=Asia/Shanghai

"$python" - "$pure/evaluations/tdmpc2-seed-$seed.json" <<'PY'
import json
from pathlib import Path
import sys

result = json.loads(Path(sys.argv[1]).read_text())
if result["env_steps"] != 10_000_000 or result["episodes"] != 256:
    raise SystemExit("Complete the pure-online 10M run and its fixed evaluation first.")
PY

mkdir -p "$output"/{logs,evaluations}
exec > >(tee -a "$output/logs/workflow.log") 2>&1
date --iso-8601=seconds
export PUFFERDRIVE_EXPERT_MANIFEST="$output/initial-replay/manifest.json"
export PUFFERDRIVE_DRIVING_EXPERIMENT=1
if [[ ! -f $PUFFERDRIVE_EXPERT_MANIFEST ]]; then
    "$python" "$repository/tdmpc2/envs/build_pufferdrive.py" "$drive" > "$output/logs/build.log" 2>&1
    "$python" "$base/check_expert_inverse.py" --maps "$drive/resources/drive/binaries/training" --sample 10000 \
        --output "$output/evaluations/expert-inverse-feasibility.json" --replay-dir "$output/initial-replay"
fi
bash "$base/run.sh" h3 10000000 "$seed"
"$python" "$base/finalize_online.py" --output "$output" --seed "$seed"
date --iso-8601=seconds
