#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p logs reports build
exec 9>>logs/pipeline.lock
if ! flock -n 9; then echo "vehicle_v1/pilot_01 queue already active"; exit 0; fi
export CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1
exec >>logs/pipeline.log 2>&1
echo "$$" > logs/pipeline.pid
stamp() { printf '%s %s\n' "$(date --iso-8601=seconds)" "$*"; }
stage() { stamp "$*"; printf '%s\n' "$*" >logs/stage; }
trap 'stamp "exit=$? stage=$(cat logs/stage)"' EXIT
if [[ -f reports/finished.json && -s REPORT.md ]]; then stage completed; exit 0; fi
stage start
../cpu.sh -c 'import json;from pathlib import Path as P; assert all(json.loads(P(f).read_text())["pass"] for f in ("../reports/acceptance.json","reports/test_cpu.json"));assert P("../ACCEPTANCE.md").is_file()'
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader
if [[ ! -f reports/test_gpu.json ]]; then
 stage gpu_check
 ./run.sh pilot_test.py --gpu
fi
for g in common B D Dplus; do
 if [[ ! -f "$g/logs/complete.json" ]]; then
   stage "train $g"
   ./run.sh train.py --group "$g"
   test -f "$g/logs/complete.json"
 fi
 stage "status $g"
 ../cpu.sh results.py --partial
 if [[ "$g" = common && ! -f reports/parent_check.json ]]; then
    stage parent_check
    ./run.sh verify_parent.py
 fi
 ../cpu.sh telemetry.py
done
stage report
../cpu.sh results.py
../cpu.sh -c 'import json,datetime; from pathlib import Path as P; assert P("REPORT.md").stat().st_size>0; P("reports/finished.json").write_text(json.dumps(dict(updates=700000,ended=datetime.datetime.now().astimezone().isoformat())))'
stage completed
