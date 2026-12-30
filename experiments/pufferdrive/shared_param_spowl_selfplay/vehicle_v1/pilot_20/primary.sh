#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source gate.sh
exec 9>logs/run.lock
flock -n 9
trap 'echo "EARLY_EXIT $? $(date -Is)"' EXIT
phase(){
  echo "PHASE $* $(date -Is)"
  echo "$*" >logs/phase.new
  mv logs/phase.new logs/phase
}
step(){
  local arm=$1 mode=$2 until=$3 tag=$1.$3 parent=${4:-zero}
  if [[ -f logs/$tag.ok ]];then return;fi
  phase "$tag"
  bash run.sh prepare.py "$arm" "$parent"
  gpu_wait
  MODE="$mode" bash cmd.sh "$arm" "$arm/pilot_01/train.py" --group common --until "$until" >>"logs/$arm.log" 2>&1
  date -Is >logs/$tag.ok
}
verify(){
  local name=$1
  if [[ ! -s logs/$name.ok ]];then
    phase "check.$name"
    bash cmd.sh D verify20.py "$name" >>logs/checks.log 2>&1
    date -Is >logs/$name.ok
  fi
}
test -f logs/zero.ok
phase D.wait_first_pairs
test -f logs/zero.ok
test -s Off/update1.pt
if [[ ! -s bulk/zero/pairs/0.pt ]];then
    (flock 7; [[ -s bulk/zero/pairs/0.pt ]] || CUDA_VISIBLE_DEVICES="" bash run.sh worker.py zero 0 >>logs/collection.log 2>&1) 7>logs/pairs0.lock
fi
sha256sum *.py *.sh design.json split.json eval/rosters/* >logs/D.code.sha256
phase D.first_effect
step testA A 16
step testB B 16
step testD D 16
verify first
step testD D 32
step D D 32
verify res
verify dfirst
step D D 50000
bash run.sh audit20.py D 50000 >logs/D.audit.50000
bash cmd.sh D verify20.py stage D 50000
phase D.50000.ready
date -Is >logs/D.short
date -Is >logs/early.ok
