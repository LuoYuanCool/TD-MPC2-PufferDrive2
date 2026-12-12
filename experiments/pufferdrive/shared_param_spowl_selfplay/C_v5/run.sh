#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec /home/liangshuang/tdmpc2/.venv/bin/python -B -u pipeline.py
