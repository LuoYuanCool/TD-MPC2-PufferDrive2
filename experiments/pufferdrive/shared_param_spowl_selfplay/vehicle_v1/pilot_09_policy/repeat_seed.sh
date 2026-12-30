#!/usr/bin/env bash
# Run two pre-set repeats of the final D/E contrast. Each starts from the original 350K EMA.
set -euo pipefail
cd -- "$(dirname -- "$0")"
seed=$1
case "$seed" in 910|911) ;; *) exit 2;; esac
dst="../pilot_09_policy_s$seed"
mkdir "$dst"
mkdir "$dst"/{A,data,cache,logs}
cp -p core09.py run.sh sim09.py select09.py score09.py refresh09.py advance09.py loop.sh "$dst/"
sed -e "s/seed=909,/seed=$seed,/" -e 's/weight_ref=1.0,/weight_ref=32.0,/' train09.py > "$dst/train09.py"
cp -p A/{dev,test}.{csv,json} "$dst/A/"
cp -p data/{cache.pt,identity.json} "$dst/data/"
cd "$dst"
exec >logs/repeat.log 2>&1
trap 'code=$?; echo "$(date -Is) exit=$code"' EXIT
echo "$(date -Is) starting seed $seed"
bash run.sh train09.py init
bash run.sh train09.py warm
bash run.sh refresh09.py schedule
bash run.sh refresh09.py D 0 0 >logs/D00.log 2>&1 &
p=$!
bash run.sh refresh09.py D 0 1 >logs/D01.log 2>&1
wait "$p"
bash loop.sh D &
p=$!
bash loop.sh E
wait "$p"
for split in dev test;do bash run.sh score09.py --split "$split" --runs A D E;done
echo "$(date -Is) complete"
