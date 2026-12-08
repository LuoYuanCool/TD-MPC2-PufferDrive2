#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
while kill -0 "$(cat prep_v2.pid)" 2>/dev/null && ps -p "$(cat prep_v2.pid)" -o stat= | awk '!/^Z/ {found=1} END {exit !found}'; do
    sleep 5
done
test -f v2_unsat_config.json
exec bash ../run_preflight.sh "$PWD/preflight_v2.py"
