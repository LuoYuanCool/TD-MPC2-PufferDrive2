#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
second="$here/../native_gamma098"
mkdir -p "$here/logs" "$second/logs"
exec 9>"$here/logs/sequence.lock"
flock -n 9 || { echo "The two-stage experiment is already running."; exit 1; }
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TZ=Asia/Shanghai MPLBACKEND=Agg
python="$repo/.venv/bin/python"
exec > >(tee -a "$here/logs/sequence.log") 2>&1

retry_training() {
    local attempt
    for attempt in 1 2 3; do
        if "$@"; then return 0; fi
        if [[ "$attempt" != 3 ]]; then
            echo "Training process exited, retrying from the local experiment checkpoint."
            sleep 15
        fi
    done
    return 1
}

echo "$(date --iso-8601=seconds) Starting A"
retry_training "$python" -B "$here/train_scratch.py"
"$python" -B "$here/report.py"
echo "$(date --iso-8601=seconds) A results saved, starting B"
retry_training bash "$second/run.sh"
"$python" -B "$second/report.py"
echo "$(date --iso-8601=seconds) Both experiments complete"
