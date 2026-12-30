#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
arm=$1
exec >>"logs/$arm.log" 2>&1
trap 'echo "$(date -Is) exit=$?"' EXIT
echo "$(date -Is) starting $arm"
./run.sh train08.py "$arm"
./run.sh eval08.py "$arm" --variant ema
./run.sh eval08.py "$arm" --variant raw
echo "$(date -Is) complete $arm"
