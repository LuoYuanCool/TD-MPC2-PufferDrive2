#!/usr/bin/env bash
# Run from a fresh vehicle_v1/pilot_09_policy with sibling Pilot05 and Pilot08 outputs intact.
set -euo pipefail
cd -- "$(dirname -- "$0")"
test ! -e warm/actor.pt
test ! -e ../pilot_09_policy_keep
mkdir -p A B C data cache logs
bash run.sh sim09.py prepare
bash run.sh sim09.py A dev
bash run.sh sim09.py A test
bash paired.sh
bash keep.sh
while tmux has-session -t '=p09_keep' 2>/dev/null;do sleep 3;done
cd ../pilot_09_policy_keep
test -s scores_test.json
bash closed.sh
