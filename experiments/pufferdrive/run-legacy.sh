#!/usr/bin/env bash
set -euo pipefail

output=$(cd -- "$(dirname -- "$0")" && pwd)
repository=$(cd -- "$output/../.." && pwd)
drive=${PUFFERDRIVE_REPO:-/home/liangshuang/pufferdrive/PufferDrive}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_HOME=/usr/local/cuda-12.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=8
export TORCHINDUCTOR_CACHE_DIR="$repository/.inductor-cache"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg TZ=Asia/Shanghai
source "$repository/.venv/bin/activate"
cd "$drive"

args=(
    task=pufferdrive-sdc model_size=5 obs=state episodic=true steps=10000000
    enable_wandb=false save_video=false
    "hydra.run.dir=$output/logs/hydra/\${seed}" hydra.job.chdir=false
    "+drive_output=$output"
    "+drive_map_dir=$drive/resources/drive/binaries/training"
    "+drive_validation_dir=$drive/resources/drive/binaries/validation"
    +drive_num_maps=10000 +drive_envs=16 +drive_workers=8
    +drive_eval_seed=20261119 +drive_eval_scenarios=256 +drive_checkpoint_freq=100000
    "+drive_gpu_index=$CUDA_VISIBLE_DEVICES"
)

for seed in 1 2 3; do
    echo "$(date --iso-8601=seconds) TD-MPC2 seed $seed, 10,000,000 environment steps"
    python "$repository/tdmpc2/train.py" "${args[@]}" "seed=$seed" \
        >> "$output/logs/tdmpc2-seed-$seed.log" 2>&1
done

for seed in 1 2 3; do
    echo "$(date --iso-8601=seconds) matched PPO seed $seed, 10,000,000 environment steps"
    python "$repository/tdmpc2/pufferdrive_ppo.py" --output "$output" --seed "$seed" \
        >> "$output/logs/ppo-seed-$seed.log" 2>&1
done

python "$repository/tdmpc2/pufferdrive_report.py" --output "$output"
echo "$(date --iso-8601=seconds) completed all PufferDrive TD-MPC2 experiments"
