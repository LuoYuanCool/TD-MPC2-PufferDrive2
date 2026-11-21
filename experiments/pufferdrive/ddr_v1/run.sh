#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(cd -- "$run_dir/../../.." && pwd)
drive_dir=${PUFFERDRIVE_REPO:-/home/liangshuang/pufferdrive/PufferDrive}
mkdir -p "$run_dir"/{configs,logs,evaluations,checkpoints,figures}
exec 9>"$run_dir/logs/run.lock"
flock -n 9 || { echo "DDR-v1 is already running."; exit 1; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_HOME=/usr/local/cuda-12.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=8 TORCHINDUCTOR_CACHE_DIR="$repo_dir/.inductor-cache"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg TZ=Asia/Shanghai
source "$repo_dir/.venv/bin/activate"
python "$repo_dir/tdmpc2/envs/build_pufferdrive.py" "$drive_dir" > "$run_dir/logs/build.log" 2>&1
cd "$drive_dir"
python "$repo_dir/tdmpc2/train.py" task=pufferdrive-sdc model_size=5 obs=state episodic=true \
  steps=10000000 horizon=3 seed=1 batch_size=256 enable_wandb=false save_video=false \
  "hydra.run.dir=$run_dir/logs/hydra/1" hydra.job.chdir=false \
  "+drive_output=$run_dir" +drive_adapter_version=womd-sdc-replay-v2 \
  "+drive_map_dir=$drive_dir/resources/drive/binaries/training" \
  "+drive_validation_dir=$drive_dir/resources/drive/binaries/validation" \
  "+drive_validation_ids=$run_dir/configs/validation-map-ids.json" \
  +drive_num_maps=10000 +drive_envs=16 +drive_workers=8 \
  +drive_eval_seed=20261119 +drive_eval_scenarios=256 +drive_checkpoint_freq=100000 \
  +drive_gpu_index=0 +drive_exploration_metrics=true eval_episodes=256 eval_freq=500000 \
  +drive_reward_mode=ddr_v1 "+drive_reward_file=$repo_dir/tdmpc2/envs/ddr_v1.json" \
  '+drive_eval_steps=[250000,500000,1000000,2000000,5000000,10000000]' \
  2>&1 | tee -a "$run_dir/logs/tdmpc2-seed-1.log"
python "$run_dir/report.py"
