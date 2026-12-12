#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin=${PYTHON_BIN:-/home/liangshuang/tdmpc2/.venv/bin/python}
for arm in B1 B2; do
    "$python_bin" -u train_cv3_b.py --group "$arm" --eval-milestones
    # Resume after interruption can land exactly on a checkpoint before its evaluation.
    for step in 4000 10000 20000 50000 100000 150000 200000; do
        "$python_bin" -u evaluate_cv3_b.py --group "$arm" --step "$step" --track homo_actor
    done
done
for arm in B1 B2; do
    for track in target_reward_mppi_bg_same_actor target_spowl_bg_same_actor target_spowl_bg_ppo target_actor_bg_ppo target_spowl_bg_10m_actor; do
        "$python_bin" -u evaluate_cv3_b.py --group "$arm" --step 200000 --track "$track"
    done
done
"$python_bin" -u eval_and_report_cv3_b.py
