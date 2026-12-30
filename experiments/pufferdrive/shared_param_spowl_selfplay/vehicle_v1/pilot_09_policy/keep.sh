#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
dst=../pilot_09_policy_keep
mkdir "$dst"
mkdir "$dst"/{logs,A,B,C,data,cache}
cp -p core09.py run.sh sim09.py select09.py score09.py refresh09.py advance09.py verify09.py seed_stats09.py closed.sh loop.sh paired.sh final.sh "$dst/"
sed 's/weight_ref=1.0,/weight_ref=32.0,/' train09.py >"$dst/train09.py"
cp -p A/{dev,test}.{csv,json} "$dst/A/"
cp -p data/{cache.pt,identity.json} "$dst/data/"
cd "$dst"
grep -q 'weight_ref=32.0,' train09.py
tmux new-session -d -s p09_keep 'bash paired.sh'
