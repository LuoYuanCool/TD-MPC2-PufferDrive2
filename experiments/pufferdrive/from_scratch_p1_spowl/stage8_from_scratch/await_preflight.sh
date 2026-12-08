#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
while systemctl --user is-active --quiet p1-spowl-stage8-equivalence.service; do
    sleep 10
done
exec bash run_preflight.sh preflight.py
