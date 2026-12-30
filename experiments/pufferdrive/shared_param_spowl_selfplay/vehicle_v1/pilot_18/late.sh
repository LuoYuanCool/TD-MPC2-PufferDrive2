#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/pilot_01:$PWD/pilot_02_mppi:$PWD/pilot_03_actor:$PWD/pilot_04_collection:$PWD/pilot_05_ego"
bash run.sh pilot_02_mppi/train02.py --group T1 --end 310000
bash run.sh pilot_03_actor/train03.py --group R0
bash run.sh pilot_05_ego/train05.py
bash run.sh export17.py
