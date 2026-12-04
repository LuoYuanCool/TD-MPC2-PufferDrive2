#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env61.sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for k in P0 P1; do
 "$py" run_crn.py "$k" --one
 "$py" run_crn.py "$k" --repeat --one
 "$py" - "$k" <<'PY'
import numpy as np,json,sys
from pathlib import Path
cfg=json.load(open('configs/crn_64.json')); name='crn_'+sys.argv[1]+'_'+str(cfg['planning_seeds'][0])+'_';f='%03d.npz'%cfg['offsets'][0]
a,b=[np.load(Path('stage6_1')/(name+str(i))/f) for i in range(2)]
mask=a['flags'][:,:,0].astype(bool)
checks={k:np.array_equal(a[k][mask],b[k][mask]) for k in a.files}
print('paired repeat',sys.argv[1],checks,flush=True)
with open('results/crn_repeat_'+sys.argv[1]+'.json','w') as f:json.dump(checks,f)
assert all(checks.values())
PY
done
"$py" run_crn.py P0 &
pid=$!
"$py" run_crn.py P1
wait "$pid"
