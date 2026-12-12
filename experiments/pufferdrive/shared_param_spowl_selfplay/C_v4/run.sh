#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p logs
exec 9>logs/pipeline.lock
flock -n 9 || { echo 'C_v4 pipeline already owns this lock'; exit 1; }
py=${PYTHON_BIN:-/home/liangshuang/tdmpc2/.venv/bin/python}
# Released only after all descendants exit. Each mode has independent state.
if [[ ! -f smoke/logs/complete.json ]]; then
    if [[ ! -f smoke/checkpoints/resume.pt ]]; then
        "$py" -u train.py --smoke --smoke-split
    fi
    "$py" -u train.py --smoke
    [[ -f smoke/logs/complete.json ]]
fi
"$py" -u train.py
# A safe signal exit intentionally leaves the remaining steps pending.
if [[ -f logs/complete.json ]]; then
    "$py" -u eval_results.py
    "$py" -u publish.py
fi
