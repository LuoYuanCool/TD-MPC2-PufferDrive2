#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run_dir="$(pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec 8>logs/assessment.lock
flock -n 8
python3 -u - <<'PY'
from pathlib import Path
import subprocess
from migration_inputs import ROOT, schedule

jobs = sorted(schedule(), key=lambda item: (item[1] != 10_000_000, item[0] not in ("struct_mppi", "p1")))
for model, step in jobs:
    wrapped = ROOT.parent / "ppr_v1/ppr-python"
    subprocess.run([wrapped, ROOT/"measure.py", model, str(step)], check=True)
PY
../ppr_v1/ppr-python "$run_dir/verify_learning.py"
../ppr_v1/ppr-python "$run_dir/aggregate.py"
