#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
bash "$here/../run_preflight.sh" "$here/verify_sampler_v2.py"
exec bash "$here/../run_preflight.sh" "$here/pipeline_v2.py"
