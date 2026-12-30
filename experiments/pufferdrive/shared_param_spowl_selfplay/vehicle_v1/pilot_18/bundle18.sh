#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
  quick) tar czf logs/quick18.tar.gz --exclude='*.pt' quick eval/rosters logs/{quick*,ref*,check,lock}.log logs/selected_code.sha256 ;;
  rl) tar czf logs/rl18.tar.gz logs/{base.log,monitor.log,rl.csv,rl_code.sha256,sat.json,smoke.log} pilot_*/*.py pilot_*/configs/*.json pilot_*/*/configs/*.json pilot_*/*/logs/{progress,training}.jsonl pilot_*/*/logs/complete.json pilot_0[235]*/*/logs/{collection,optimizer}.jsonl pilot_05_ego/R0-LR/logs/export.json ;;
  final)
    test -s eval/pairs.csv
    sha256sum *.py *.sh pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt correction/{warm,cache,data0}.pt formal/?/{round9,policy}.pt >logs/completed.sha256
    tar czf logs/final18.tar.gz --exclude='*.pt' formal eval correction logs/{completed.sha256,collect*.log,full.log,formal_*.log,eval_*.log} ;;
  *) exit 1 ;;
esac
sha256sum logs/"$1"18.tar.gz
