#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test -s logs/diag.done && test -s logs/eval.done && test -s logs/full.done || exit 1
bash run.sh metrics19.py
sha256sum *.py *.sh [BC]?/pilot_*/*.py zero/pilot_*/*.py >logs/finalcode.sha256
sha256sum initial.pt branches/*/*.pt heldout/*/*.pt heldout/states.pt zero/pilot_01/common/checkpoints/step-00000000.pt [BC]?/update*.pt [BC]?/pilot_*/*/checkpoints/step-*.pt C?/pilot_05_ego/R0-LR/checkpoints/inference-ema*.pt correction/{warm,cache,data0}.pt formal/A/{round9,policy}.pt >logs/weights.sha256
stat -Lc '%n,%s,%i,%y' zero/pilot_01/common/checkpoints/resume.pt [BC]?/pilot_*/*/checkpoints/resume-*.pt >logs/full_paths.csv
touch logs/stop.watch
tar czf bulk/records.tar.gz --transform='s|/aux.jsonl$|/task_aux.jsonl|' --exclude='*.pt' --exclude='*.lock' --exclude='*.so' --exclude='*/checkpoints' --exclude='*/cache' --exclude='*.tmp' *.py *.sh *.json *.csv [BC]? zero Off S logs branches heldout dev eval diag tables formal correction
sha256sum bulk/records.tar.gz
