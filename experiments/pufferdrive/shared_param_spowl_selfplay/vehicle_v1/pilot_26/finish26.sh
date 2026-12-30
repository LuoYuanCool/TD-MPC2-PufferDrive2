#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test -f P26B/proof/final.json
for mode in raw ema; do
 for traffic in womd self;do
  test ! -e P26B/STOP || exit 0
  if [ "$traffic" = womd ];then CUDA_VISIBLE_DEVICES= bash cmd26.sh endpoint26.py "$mode" "$traffic"
  else bash cmd26.sh endpoint26.py "$mode" "$traffic";fi
 done
done
date -Is >P26B/proof/terminal.done
