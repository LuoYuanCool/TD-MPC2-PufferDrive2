#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
a=$1
if [[ $2 == early ]];then
  for set in dev confirm;do bash run.sh locate.py "$a" "$set" 10000 20000 30000 40000 50000;done
  test -s heldout/confirm/50000.pt
  bash run.sh score20.py "$a" 10000 20000 30000 40000 50000
else
  bash run.sh locate.py "$a" dev 100000 120000 200000 {250000..350000..10000}
  bash run.sh score20.py "$a" 300000 350000
fi
date -Is >"logs/$a.$2.dev"
