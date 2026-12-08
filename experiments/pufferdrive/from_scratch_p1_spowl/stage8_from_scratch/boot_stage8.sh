#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'PY'
import json
import sys
from pathlib import Path
try:
    preflight=json.loads(Path("reports/engineering_preflight.json").read_text())
    stage=json.loads(Path("reports/pipeline_status.json").read_text())
except (OSError,ValueError):
    sys.exit(1)
sys.exit(0 if preflight["status"]=="PASS" and stage["status"] not in ("COMPLETE","HARD_FAULT") else 1)
PY
if systemctl --user is-active --quiet p1-spowl-stage8.service; then
    exit 0
fi
exec bash run_preflight.sh pipeline.py
