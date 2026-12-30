#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
B=$PWD
A=$(readlink -f storage)
T=$HOME/tdmpc2/.venv/bin/python
mkdir -p "$A/logs"
exec 9>"$A/official.lock"
flock -n 9 || { echo "Official run already active"; exit 2; }
echo "[$(date -Is)] Indexing and validating public split manifests"
./prepare.sh --follow --workers 12 > "$A/logs/prepare_v2.log" 2>&1
echo "[$(date -Is)] Checking all GCS object hashes"
./prep_python.sh "$B/ranges.py" --verify >> "$A/logs/hash.log" 2>&1
echo "[$(date -Is)] Checking reference rollouts and cached controller parity"
./bb.sh "$B/parity.py" >> "$A/logs/parity.log" 2>&1
./bb.sh "$B/check_fast.py" >> "$A/logs/check_fast.log" 2>&1
echo "[$(date -Is)] Starting closed-loop evaluation"
./bb.sh "$B/batch.py" official --workers 12 --chunk 100 >> "$A/logs/batch.log" 2>&1
echo "[$(date -Is)] Aggregating full precision scores"
"$T" -B "$B/aggregate.py" official
./bb.sh "$B/parity.py" --compare >> "$A/logs/parity.log" 2>&1
"$T" -B "$B/report.py"
"$T" -B "$B/audit_results.py"
echo "[$(date -Is)] Finished"
