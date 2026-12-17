#!/bin/bash
set -eu
cd "$(dirname "$0")"
CUDA_VISIBLE_DEVICES='' nice -n 12 ./run.sh stats02status.py
date -Is
for f in logs/frozen-02.log logs/paired.log; do
  if [[ -e "$f" ]]; then
    tail -n 3 "$f"|cut -c1-200
  fi
done
grep '^|[BDT]' STATUS.md|tail -n 4
