#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/base.lock
flock -n 9
echo $$ >logs/pid
trap 'echo "SHARED_EXIT $? $(date -Is)"' EXIT
export CUDA_VISIBLE_DEVICES=0
date -Is
sha256sum -c logs/rl_code.sha256
for phase in common D; do
  bash run.sh pilot_01/train.py --group "$phase"
  test -s "pilot_01/$phase/logs/complete.json"
done
bash late.sh
test -s pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt
echo "END_RL $(date -Is)"
if ! test -s correction/cache.pt;then
  printf '%s\n' 0 1 2 3 | xargs -n1 -P4 bash -c 'bash run.sh collect17.py shard "$0" 4 >"logs/collect_$0.log" 2>&1'
  bash run.sh collect17.py pack
fi
bash run.sh correct17.py warm
bash run.sh collect17.py round 0
echo "SHARED_READY $(date -Is)"
