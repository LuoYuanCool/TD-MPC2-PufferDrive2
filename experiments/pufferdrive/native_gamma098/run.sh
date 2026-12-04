#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
drive=${PUFFERDRIVE_REPO:-/home/liangshuang/pufferdrive/PufferDrive}
mkdir -p "$here"/{logs,evaluations,configs,checkpoints}
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.8
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=8 TORCHINDUCTOR_CACHE_DIR="$repo/.inductor-cache" TZ=Asia/Shanghai MPLBACKEND=Agg
source "$repo/.venv/bin/activate"
python -B "$here/checkpoint_output.py" --recover
cd "$drive"
python -B "$repo/tdmpc2/train.py" task=pufferdrive-sdc model_size=5 obs=state episodic=true \
    steps=10000000 horizon=3 seed=1 batch_size=256 discount_min=0.98 enable_wandb=false save_video=false \
    "hydra.run.dir=$here/logs/hydra/1" hydra.job.chdir=false \
    "+drive_output=$here" +drive_adapter_version=womd-sdc-replay-v2 \
    "+drive_map_dir=$drive/resources/drive/binaries/training" \
    "+drive_validation_dir=$drive/resources/drive/binaries/validation" \
    "+drive_validation_ids=$repo/experiments/pufferdrive/migration_fixed/h3-10000000-steps/configs/validation-map-ids.json" \
    +drive_num_maps=10000 +drive_envs=16 +drive_workers=8 +drive_gpu_index=0 \
    +drive_eval_seed=20261119 +drive_eval_scenarios=256 eval_episodes=256 eval_freq=500000 \
    +drive_exploration_metrics=true +drive_checkpoint_freq=100000 \
    '+drive_eval_steps=[500000,1000000,2000000,5000000,10000000]' \
    2>&1 | tee -a "$here/logs/tdmpc2-seed-1.log" | python -B "$here/checkpoint_output.py"
