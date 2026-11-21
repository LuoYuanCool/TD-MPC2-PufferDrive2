#!/usr/bin/env bash
set -euo pipefail

preset=${1:-h3}
steps=${2:-10000000}
seed=${3:-1}
case "$preset" in
    h3) horizon=3 ;;
    h10) horizon=10 ;;
    *) echo 'Use h3 or h10 as the first argument.' >&2; exit 2 ;;
esac
[[ $steps =~ ^[1-9][0-9]*$ && $steps -ge 1000 && $seed =~ ^[0-9]+$ ]]

base=$(cd -- "$(dirname -- "$0")" && pwd)
repository=$(cd -- "$base/../../.." && pwd)
output="$base/$preset-$steps-steps"
if [[ -n ${PUFFERDRIVE_EXPERT_MANIFEST:-} ]]; then
    output="$output-expert-init"
fi
drive=${PUFFERDRIVE_REPO:-/home/liangshuang/pufferdrive/PufferDrive}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_HOME=/usr/local/cuda-12.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=8
export TORCHINDUCTOR_CACHE_DIR="$repository/.inductor-cache"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg TZ=Asia/Shanghai
source "$repository/.venv/bin/activate"
extra_args=()
if [[ ${PUFFERDRIVE_DRIVING_EXPERIMENT:-0} == 1 ]]; then
    extra_args=(+drive_exploration_metrics=true eval_episodes=256 eval_freq=500000)
fi
if [[ -n ${PUFFERDRIVE_EXPERT_MANIFEST:-} ]]; then
    manifest=$(realpath -- "$PUFFERDRIVE_EXPERT_MANIFEST")
    extra_args+=("+drive_expert_manifest=$manifest")
fi
mkdir -p "$output"/{configs,checkpoints,logs,evaluations,figures,videos}
git -C "$repository" rev-parse HEAD > "$output/configs/tdmpc2-revision.txt"
git -C "$drive" rev-parse HEAD > "$output/configs/pufferdrive-revision.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$output/configs/gpu.csv"
python "$repository/tdmpc2/envs/build_pufferdrive.py" "$drive" > "$output/logs/build.log" 2>&1
cd "$drive"
python "$repository/tdmpc2/train.py" task=pufferdrive-sdc model_size=5 obs=state episodic=true \
    "steps=$steps" "horizon=$horizon" "seed=$seed" enable_wandb=false save_video=false \
    "hydra.run.dir=$output/logs/hydra/$seed" hydra.job.chdir=false \
    "+drive_output=$output" +drive_adapter_version=womd-sdc-replay-v2 \
    "+drive_map_dir=$drive/resources/drive/binaries/training" \
    "+drive_validation_dir=$drive/resources/drive/binaries/validation" \
    +drive_num_maps=10000 +drive_envs=16 +drive_workers=8 \
    +drive_eval_seed=20261119 +drive_eval_scenarios=256 +drive_checkpoint_freq=100000 \
    "+drive_gpu_index=$CUDA_VISIBLE_DEVICES" "${extra_args[@]}" 2>&1 | tee -a "$output/logs/tdmpc2-seed-$seed.log"
