#!/bin/bash
set -eu
cd "$(dirname "$0")"
source ./env61.sh
exec 9>logs/resume_stage61.lock
flock -n 9 || exit 0
ready() { /usr/bin/python3 ../stage6_hybrid_phys_mppi/available_devices.py --probe; }
do_replays() {
    for version in 5 6; do
        "$py" replay_h5.py "$version" P1 $(seq 0 16 240) >>"logs/replay${version}_P1.log" 2>&1 || return 1
    done
    "$py" localize.py >> logs/localize.log 2>&1 || return 1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    "$py" run_crn.py P1 --one >>logs/crn.log 2>&1 || return 1
    "$py" run_crn.py P1 --one --repeat >>logs/crn.log 2>&1 || return 1
    "$py" - <<'PY'
import json
from pathlib import Path
import numpy as np
spec=json.loads(Path('configs/crn_64.json').read_text())
seed=spec['planning_seeds'][0]; off=spec['offsets'][0]
a,b=[np.load(Path('stage6_1')/f'crn_P1_{seed}_{rep}'/f'{off:03d}.npz') for rep in (0,1)]
ma=a['flags'][:,:,0].astype(bool);mb=b['flags'][:,:,0].astype(bool)
checks={'active':np.array_equal(ma,mb)}
checks.update({k:np.array_equal(a[k][ma],b[k][mb]) for k in a.files})
p=Path('results/crn_repeat_P1.json')
tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(checks,indent=2)+'\n');tmp.replace(p)
assert all(checks.values()),checks
PY
}
while ! ready; do sleep 60; done
while ! do_replays; do
    if ready; then echo "Diagnostic failed with GPU available; see evaluator logs."; exit 1; fi
    while ! ready; do sleep 60; done
done
touch results/replay_stage61_finished
