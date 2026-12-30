#!/usr/bin/env bash
# E runs only after all original groups and evaluations are complete.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
echo "$(date -Is) waiting for B and D evaluations"
while [[ ! -s runs/pilot12-s1-complete ]]; do sleep 15; done
exec 9>runs/pilot12.lock
flock 9
sha256sum --quiet -c runs/sources.sha256
sha256sum --quiet -c runs/e.sha256
echo "$(date -Is) starting E"
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
df -h . runs/
out=runs/s1/E
./run.sh e/train_e.py
test -s "$out/logs/complete.json"
for k in 250000 300000; do
    printf -v ck '%s/checkpoints/step-%08d.pt' "$out" "$k"
    if [[ ! -s $out/eval/$k/dev.csv ]]; then ./run.sh ../pilot_11/eval11.py "$ck" dev; fi
    if [[ ! -s $out/eval/$k/reward.csv ]]; then ./run.sh reward12.py "$ck"; fi
done
for split in self test replication; do
    if [[ ! -s $out/eval/300000/$split.csv ]]; then ./run.sh ../pilot_11/eval11.py "$ck" "$split"; fi
done
./run.sh - <<'PY'
import results12 as r
r.training("ABCDE")
r.evaluate("ABCDE")
PY
if [[ ! -s $out/eval/entropy.csv ]]; then ./run.sh entropy12.py E; fi
date -Is > runs/pilot12-s1-with-e-complete
echo "$(date -Is) E evaluated"
