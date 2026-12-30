#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>logs/watch.lock
flock -n 8
old=""
while true; do
    new="$(stat -c '%i %s' pilot_*/*/checkpoints/resume.pt pilot_*/*/logs/progress.jsonl 2>/dev/null || true)"
    if [[ "$old" != "$new" ]]; then
        date -Is
        bash run.sh monitor17.py --sat
        old="$new"
    fi
    if [[ -s pilot_05_ego/R0-LR/logs/complete.json ]] || ! kill -0 "$(cat logs/pid)" 2>/dev/null; then
        bash run.sh monitor17.py --sat
        exit
    fi
    sleep 60
done
