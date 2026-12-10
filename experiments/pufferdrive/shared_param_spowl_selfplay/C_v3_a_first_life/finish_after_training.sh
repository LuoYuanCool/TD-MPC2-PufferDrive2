#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
while [[ ! -s logs/complete.json ]]; do
    if ! systemctl --user is-active --quiet spowl-cv3-a-train.service; then
        echo "Training exited before logs/complete.json was published. See logs/run.log." >&2
        exit 1
    fi
    sleep 45
done
exec /home/liangshuang/tdmpc2/.venv/bin/python -u eval_and_report_cv3_a.py
