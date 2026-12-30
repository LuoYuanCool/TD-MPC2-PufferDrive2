#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>logs/eval.lock
flock -n 8
for arm in A B C D;do test -s "formal/$arm/complete.json";done
date -Is
run_traffic(){
  printf '%s\n' D A C B I909 | xargs -P "$2" -n1 bash -c 'bash run.sh eval18.py "$1" "$0" >>"logs/eval_$0_$1.log" 2>&1' "$1"
}
run_traffic womd 3 & a=$!
run_traffic self 2 & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
test "$status" = 0
date -Is
bash run.sh paired18.py
