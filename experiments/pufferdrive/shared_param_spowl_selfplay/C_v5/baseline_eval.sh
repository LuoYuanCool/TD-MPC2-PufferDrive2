#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py=${PYTHON_BIN:-/home/liangshuang/tdmpc2/.venv/bin/python}
out=baseline/evaluations
step=200000
src=../C_v4/evaluations/$step
dir=$out/$step
mkdir -p "$dir"
for file in default_actor.json default_actor_all_vehicles.csv default_actor_targets.csv; do
    if [[ ! -f "$dir/$file" ]]; then cp -- "$src/$file" "$dir/$file"; fi
done
for mode in all_ppo target_default target_ppo target_reward_mppi target_safe_mppi; do
    "$py" -B -u evaluate.py --step "$step" --checkpoint ../C_v4/checkpoints/step-00200000.pt --output "$out" --mode "$mode"
done
"$py" -B - <<'PY'
from pathlib import Path
import json
out = Path("baseline/evaluations/200000")
modes=("default_actor","all_ppo","target_default","target_ppo","target_reward_mppi","target_safe_mppi")
for mode in modes:
    r=json.loads((out/(mode+".json")).read_text())
    assert (r["all_agents"]["n_vehicles"],r["target_all"]["n_vehicles"],r["target_outside"]["n_vehicles"])==(1802,256,224)
p=out/"milestone_done.json"
tmp=p.with_suffix(".tmp")
tmp.write_text(json.dumps(dict(step=200000,modes=modes,default_actor_source="C_v4/evaluations/200000"))+"\n")
tmp.replace(p)
PY
