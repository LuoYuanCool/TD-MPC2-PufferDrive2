#!/usr/bin/env bash
# Training depends only on fixed G endpoints. No score is read to decide when/what to train.
set -eu
cd "$(dirname "$0")"
while ! test -s G909/actor.pt || ! test -s G910/actor.pt || ! test -s G911/actor.pt; do
    if ! tmux has-session -t pilot10_FG 2>/dev/null; then echo "G did not finish"; exit 1; fi
    sleep 10
done
echo "$(date -Is) launching six rounds"
bash batch10.sh extend10.py H I
echo "$(date -Is) completed long arms"
