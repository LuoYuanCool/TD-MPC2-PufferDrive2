#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
bash run.sh refresh09.py schedule
bash run.sh refresh09.py D 0 0 &
first=$!
bash run.sh refresh09.py D 0 1
wait "$first"
bash loop.sh D &
p=$!
bash loop.sh E
wait "$p"
for s in dev test;do bash run.sh score09.py --split "$s" --runs A B C D E;done
bash run.sh verify09.py
