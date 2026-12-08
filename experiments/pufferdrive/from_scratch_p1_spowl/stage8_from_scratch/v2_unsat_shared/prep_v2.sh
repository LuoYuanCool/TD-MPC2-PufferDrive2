#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
bash ../run_preflight.sh "$here/critic_v2.py"
bash ../run_preflight.sh "$here/ttc_v2.py"
bash ../run_preflight.sh "$here/calibrate_v2.py"
