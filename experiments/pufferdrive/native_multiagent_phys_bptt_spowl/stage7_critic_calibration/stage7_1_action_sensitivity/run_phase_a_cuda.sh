#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
source env61.sh
root="$PWD/stage7_1_action_sensitivity"
mkdir -p "$root/cuda"
exec 9>"$root/cuda/task.lock"
flock -n 9 || exit 0
if [ -s "$root/phase_a_metrics.json" ] && [ -s "$root/phase_a_metrics.csv" ]; then
    exit 0
fi
if [ "${1:-}" != "--share" ]; then
    printf '%s\n' 'Waiting for the original RTX PRO 6000 to have no active compute process.'
    while true; do
        if busy=$(/usr/bin/nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader,nounits) &&
            [ -z "$busy" ] &&
            "$py" ../stage6_hybrid_phys_mppi/available_devices.py --probe; then
            break
        fi
        sleep 45
    done
fi
export TORCHINDUCTOR_CACHE_DIR="$root/cuda/inductor"
if [ ! -f "$root/cuda/replay_alignment.json" ]; then
    "$py" -u "$root/replay_phase_a.py" --device cuda:0 --output-dir "$root/cuda"
fi
"$py" - "$root" <<'PY'
import json
from pathlib import Path
import shutil
import sys

import numpy as np

root = Path(sys.argv[1])
run = root/'cuda'
m = json.loads((run/'replay_alignment.json').read_text())
worst = max(max(pair) for pair in m['maximum'].values())
print('CUDA maximum absolute score error',worst,flush=True)
if worst >= 1e-4:
    raise SystemExit('Phase A stopped at CUDA alignment gate; inspect cuda/replay_alignment.json')
rows = json.loads((run/'replayed_candidate_index.json').read_text())
with np.load(run/'replayed_candidate_tensors.npz') as f:
    mask = [r['horizon']!=1 and r['has_terminal_endpoint'] for r in rows]
    if not np.array_equal(f['real_valid'],mask):
        raise SystemExit('Phase A stopped because the original native endpoint mask differs')
previous = root/'cpu'
previous.mkdir(exist_ok=True)
for name in ('replay_alignment.json','replayed_candidate_tensors.npz','replayed_candidate_index.json'):
    dest = root/name
    if dest.exists() and not (previous/name).exists():
        shutil.move(dest,previous/name)
    shutil.copy2(run/name,dest)
PY
CUDA_VISIBLE_DEVICES='' "$py" -u "$root/phase_a_analysis.py" --device cpu
"$py" -u "$root/render_phase_a.py"
