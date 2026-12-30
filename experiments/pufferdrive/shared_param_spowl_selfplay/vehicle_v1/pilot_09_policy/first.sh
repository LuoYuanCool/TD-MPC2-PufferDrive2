#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec >>logs/fitB.log 2>&1
trap 'code=$?; echo "$(date -Is) exit=$code"' EXIT
echo "$(date -Is) starting"
bash run.sh train09.py init
bash run.sh train09.py warm
bash run.sh train09.py B
bash run.sh sim09.py B dev B/actor.pt
echo "$(date -Is) complete"
