#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
while [[ ! -s REPORT_STAGE6_HYBRID_MPPI.md ]]; do
    if bash run.sh >>logs/run.log 2>&1; then exit 0; fi
    if [[ -n "$(/usr/bin/python3 available_devices.py)" ]]; then
        echo "$(date -Is) Evaluation failed on an initialized driver. See evaluator logs." >>logs/recovery.log
        exit 1
    fi
done

