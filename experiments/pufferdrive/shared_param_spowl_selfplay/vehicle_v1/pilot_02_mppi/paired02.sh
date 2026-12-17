#!/bin/bash
# Run only after the eleven official cells exist. Re-entry checks each branch's own last boundary.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
exec 9>logs/paired.lock
flock -n 9
if [[ ! -s budget.json ]]; then
    CUDA_VISIBLE_DEVICES='' nice -n 10 ./run.sh report02.py frozen
fi
end=$(python3 -B -c 'import json;print(json.load(open("budget.json"))["end"])')
[[ "$end" == '310000' || "$end" == '330000' ]]
for group in T0 T1; do
    ./run.sh train02.py --group "$group" --end "$end"
    CUDA_VISIBLE_DEVICES='' nice -n 10 ./run.sh train_summary.py
done
./run.sh suite02.py final
CUDA_VISIBLE_DEVICES='' nice -n 10 ./run.sh report02.py final
echo 'FINISHED paired'
