#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/finalize.lock
flock -n 9
trap 'echo "POST_EXIT $? $(date -Is)"' EXIT
wait_for() {
 until [[ -s "$1" ]];do
  if [[ -e logs/stop ]];then exit 3;fi
  sleep 30
 done
}
wait_for stage1_gate.json
grep -q '"FAIL"' stage1_gate.json
echo "POST_ANALYSIS $(date -Is)"
bash run.sh panel21.py 140000
bash run.sh channels21.py 140000
wait_for evidence/actionchecks/A/139000.json
bash run.sh effect21.py 140000
wait_for heldout/diagnostic/A_140000.pt
for a in D20 A D;do
 while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) < 3500 ));do sleep 30;done
 if [[ $a == D20 ]];then sources="D_140000 A_140000";else sources="50000 D20_140000 D_140000 A_140000";fi
 bash cmd.sh D objective21.py "$a" 140000 $sources >>logs/native.$a.log 2>&1
done
bash run.sh tracking21.py 140000
wait_for logs/passive.done
bash run.sh matrix21.py
flock logs/binaries.lock true
bash run.sh files21.py
bash run.sh review21.py
bash run.sh bundle21.py
date -Is >logs/finalized
