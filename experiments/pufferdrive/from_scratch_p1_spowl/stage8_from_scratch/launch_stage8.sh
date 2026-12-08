#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
while systemctl --user is-active --quiet p1-spowl-stage8-restore-smoke.service; do
    sleep 10
done
exec bash run_preflight.sh pipeline.py
