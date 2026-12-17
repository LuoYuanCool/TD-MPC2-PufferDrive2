#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=/home/liangshuang/tdmpc2/tdmpc2:/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.mpl" MPLBACKEND=Agg TORCHINDUCTOR_CACHE_DIR="$PWD/.cache" TRITON_CACHE_DIR="$PWD/.cache"
py=/home/liangshuang/tdmpc2/.venv/bin/python
run() {
    echo "$(date -Is) $*" >> resources.log
    /usr/bin/time -a -o resources.log -f "$* %e s %U user %S sys %M KiB" nice -n 15 "$py" -B -u "$@"
}
if [ ! -e resources ]; then ln -s /home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/resources resources; fi
if [ ! -f native/observer.so ]; then run build.py; fi
case "${1:-all}" in
    smoke) run collect.py ;;
    fixed) run collect.py fixed ;;
    train) run collect.py train ;;
    M1|m1) run collect.py fixed; run audit.py; run m1.py ;;
    M2|m2) run collect.py fixed; if [ ! -f m1_matches.csv ]; then run m1.py; fi; run m2.py ;;
    M3|m3) run collect.py train; run m3.py ;;
    all) run collect.py fixed; run m1.py; run m2.py; run collect.py train; run m3.py; run audit.py; run validate.py ;;
    *) echo "usage: bash run_cpu.sh [all|M1|M2|M3]"; exit 1 ;;
esac
