#!/bin/bash
# Compact, read-only extract of the run. Raw simulator checkpoints stay on this host.
set -euo pipefail
cd "$(dirname "$0")"
if [ "$1" = rl ]; then
    tar -czf logs/rl.tar.gz logs/{rl.csv,rl_code.sha256,sat.json,collect_smoke.log,reproduction.json} \
      pilot_*/*.py pilot_*/configs/*.json pilot_*/*/configs/*.json \
      pilot_*/*/logs/{training.jsonl,complete.json,progress.jsonl} pilot_0[235]*/*/logs/{collection,optimizer}.jsonl \
      pilot_05_ego/R0-LR/logs/export.json
elif [ "$1" = corr ]; then
    test -s correction/stats/maneuvers.csv
    tar -czf logs/corr.tar.gz correction/{*.csv,*.json} correction/stats/{*.csv,*.json} \
      logs/collect08_*.log logs/reproduction.json
elif [ "$1" = eval ]; then
    test -s eval/scores.csv
    sha256sum *.sh *.py pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt \
      correction/{warm,round9,policy,cache,data?}.pt >logs/inputs.sha256
    tar -czf logs/eval.tar.gz eval logs/{inputs.sha256,chain.log,monitor.log,eval_*.log}
fi
sha256sum logs/"$1".tar.gz
