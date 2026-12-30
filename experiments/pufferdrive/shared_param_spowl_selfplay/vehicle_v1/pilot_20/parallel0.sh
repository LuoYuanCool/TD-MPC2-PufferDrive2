#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source gate.sh
test -s zero/pilot_01/common/checkpoints/resume.pt
(
  flock -n 7
  [[ -s bulk/zero/pairs/0.pt ]] || CUDA_VISIBLE_DEVICES="" bash run.sh worker.py zero 0 >>logs/collection.log 2>&1
) 7>logs/pairs0.lock &
q=$!
(
  flock -n 6
  if [[ ! -f logs/Off.5008.ok ]];then
    bash run.sh prepare.py Off zero
    gpu_wait
    MODE=Off bash cmd.sh Off Off/pilot_01/train.py --group common --until 5008 >>logs/Off.log 2>&1
    date -Is >logs/Off.5008.ok
  fi
) 6>logs/off.lock
wait "$q"
