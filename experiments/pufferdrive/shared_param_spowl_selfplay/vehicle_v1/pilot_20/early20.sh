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
phase checker
bash run.sh audit20.py test >logs/checker.log
if [[ ! -s bulk/zero/pairs/0.pt ]]; then
  phase zero_pairs
  (flock 7; [[ -s bulk/zero/pairs/0.pt ]] || CUDA_VISIBLE_DEVICES="" bash run.sh worker.py zero 0 >>logs/collection.log 2>&1) 7>logs/pairs0.lock
fi
if [[ ! -s logs/locked.sha256 ]];then sha256sum *.py *.sh design.json split.json eval/rosters/* zero/pilot_01/common/checkpoints/resume.pt initial.pt bulk/zero/pairs/0.pt >logs/locked.sha256;fi
(flock 6; step Off Off 5008) 6>logs/off.lock
verify history
step testA A 16
step testB B 16
step testD D 16
verify first
step testD D 32
step D D 32
verify res
step D D 1008
verify graph
step C C 1008 D
step B B 1008
step A A 1008
verify formal
for a in D C B A;do bash run.sh audit20.py "$a" 1000;done
phase first_cycle_verified
date -Is >logs/first_cycle.ok
for a in D C B A;do
  step "$a" "$a" 50000
  bash run.sh audit20.py "$a" 50000 >logs/"$a".audit.50000
  bash cmd.sh "$a" verify20.py stage "$a" 50000
  date -Is >logs/$a.short
done
phase early_complete
date -Is >logs/early.ok
