#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>cache/pipeline.lock
flock -n 9 || { echo 'The Step 4.5 pipeline is already running'; exit 0; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=1
py="/home/liangshuang/tdmpc2/.venv/bin/python"
if [[ "${1:-}" == "--attach" ]]; then
    while pgrep -u "$(id -u)" -f '^/home/liangshuang/tdmpc2/.venv/bin/python native45.py [ab] ' >/dev/null; do sleep 15; done
fi
if [[ $(find cache -maxdepth 1 -name 'native_[ab]_[0-9][0-9].json' | wc -l) != 18 ]]; then
    bash run_native.sh >>logs/native_driver.log 2>&1
fi
if [[ ! -f results/step4_5a_openloop_summary.json ]]; then "$py" statistics45.py a >logs/statistics_a.log 2>&1; fi
if [[ ! -f results/step4_5b_summary.json ]]; then "$py" statistics45.py b >logs/statistics_b.log 2>&1; fi
if [[ ! -f results/step4_6_power_and_pool_audit.json ]]; then "$py" pool_power.py >logs/pool_power.log 2>&1; fi
if [[ -f interpretation45.py ]]; then "$py" interpretation45.py >logs/interpretation.log 2>&1; fi
"$py" report45.py >logs/report.log 2>&1
"$py" verify45.py >logs/verify.log 2>&1
for f in logs/assets.log logs/engineering.log logs/grad.log logs/plan.log logs/pilot_{a,b}.log logs/native_driver.log logs/native_{a,b}_?.log logs/statistics_{a,b}.log logs/pool_power.log logs/interpretation.log logs/report.log logs/verify.log; do
    if [[ -f "$f" ]]; then echo "[$f]"; cat "$f"; fi
done >logs/run.tmp
mv logs/run.tmp logs/run.log

