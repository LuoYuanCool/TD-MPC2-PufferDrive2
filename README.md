# TD-MPC2 on PufferDrive 2.0

当前主实验在官方原生多智能体环境中训练结构化 TD-MPC2。目标车由 TD-MPC2 的 MPPI 控制，其他受控车辆使用冻结的连续 PPO，动作取 `tanh(mean)`。目标车使用 Classic 动力学和二维连续控制，在线训练奖励为 DDR-v1，评估同时报告 DDR-v1 和 PufferDrive 原生累计回报。

## 当前架构与配置

| 模块 | 实现 |
| --- | --- |
| 结构化 Encoder | [structured_agent.py](experiments/pufferdrive/native_multiagent_ddr_v1_struct_enc_10m/structured_agent.py) 复用 P1 的自车、道路和其他车辆三路 64 维编码及池化，融合为 256 维，投影至 512 维后使用 LayerNorm 和 SimNorm(8)。输入为 1121 维单帧观测，支持批量和时序批量张量 |
| TD-MPC2 | [tdmpc2.py](tdmpc2/tdmpc2.py)、[world_model.py](tdmpc2/common/world_model.py)、[buffer.py](tdmpc2/common/buffer.py) 与 [批量规划和 Replay](tdmpc2/trainer/pufferdrive.py) 包含潜在动力学、Reward Head、Termination Head、Critic、Policy Prior 和 MPPI |
| 原生环境 | [mixed_env.py](experiments/pufferdrive/native_multiagent_tdmpc2/mixed_env.py) 与 [native_batch.c](experiments/pufferdrive/native_multiagent_tdmpc2/native_batch.c) 确定目标车并调用 [PufferDrive 2.0](vendor/PufferDrive/pufferlib/ocean/drive/drive.h)，维护背景 PPO 的状态和目标车回合 |
| DDR-v1 | [原生奖励桥接](experiments/pufferdrive/native_multiagent_ddr_v1/ddr_bridge.c)、[奖励逻辑](tdmpc2/envs/pufferdrive_ddr_v1.h) 与 [29 个参数](tdmpc2/envs/ddr_v1.json) |
| 对照与评估 | [P1 结构化 PPO](experiments/pufferdrive/native_multiagent_ppo_ddr_v1_nolstm_10m/train.py)、[扁平 TD-MPC2](experiments/pufferdrive/native_multiagent_ddr_v1) 和 [最终同协议评估](experiments/pufferdrive/tdmpc2_migration_final_eval/measure.py) |

结构化组采用 Seed 1、16 个并行场景、10,000 张 WOMD 训练地图、10,000,000 个目标车环境步、1M 在线 Replay、batch size 256、γ=0.95、H=3。固定验证使用 256 个场景，其中 224 个目标车起点在目标半径外，评估 Seed 为 20261119。[实际训练配置](experiments/pufferdrive/native_multiagent_ddr_v1_struct_enc_10m/configs/resolved.json) · [固定验证清单](experiments/pufferdrive/native_multiagent_ddr_v1_struct_enc_10m/configs/validation-map-ids.json)

## 环境与数据

已验证环境为 Linux x86-64、Python 3.10、CUDA 12.8 和单张 RTX PRO 6000 Blackwell。编译需要 GCC、OpenMP、Python 开发头文件及 X11/OpenGL 开发库。视频渲染使用 FFmpeg 和 Xvfb。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-pufferdrive.txt
export PUFFERDRIVE_REPO="$PWD/vendor/PufferDrive"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
(cd "$PUFFERDRIVE_REPO" && python -m pip install --no-build-isolation -e . && python setup.py build_ext --inplace --force)
```

将已转换的 WOMD `map_*.bin` 放入 `$PUFFERDRIVE_REPO/resources/drive/binaries/training` 和 `validation`。目录及地图编号沿用原实验。仓库内的 `vendor/PufferDrive` 与实验服务器使用的 PufferDrive `2.0` 源码一致。若同一环境已有原生 Drive 扩展，可使用现有安装。[数据准备说明](vendor/PufferDrive/README.md#dataset) · [WOMD 转换脚本](vendor/PufferDrive/data_utils/womd/post_processing.py)

原生多智能体脚本从本仓库的同级工作区读取 `pufferdrive/PufferDrive` 及 `pufferdrive/experiments/ppo_continuous_baseline`。已有服务器环境可以直接复用这两个路径。新工作区可将同级 `pufferdrive` 指向本仓库的 `vendor` 目录，然后将已训练好的 `step-2000158720.pt` 放入连续 PPO 的 `checkpoints/`。调整本地工作副本的运行路径时，请同步调整原生、扁平与结构化配置中的数据路径和连续 PPO `logs/complete.json` 中的 `final_checkpoint`。配置文件保存的是实际运行时的服务器路径与训练参数。[背景策略与运行元数据](vendor/experiments/ppo_continuous_baseline)

在新工作区首次执行前，构建背景策略的原生状态库。下面的命令从 TD-MPC2 仓库根目录执行，`PUFFERDRIVE_REPO` 指向实际用于仿真的 PufferDrive：

```bash
PPO_DIR="$(realpath "$PUFFERDRIVE_REPO/../experiments/ppo_continuous_baseline")"
mkdir -p "$PPO_DIR/build"
gcc -O2 -shared -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections \
    -Wl,--gc-sections -I "$PUFFERDRIVE_REPO/pufferlib/ocean/drive" \
    -I "$PUFFERDRIVE_REPO/raylib-5.5_linux_amd64/include" \
    "$PPO_DIR/native_state.c" -lm -o "$PPO_DIR/build/native_state.so"
```

## 结构化 TD-MPC2 训练与评估

在仓库根目录运行下列命令。实验原有的 `run.sh` 可在服务器原工作区运行。这里直接用已激活的 Python 环境启动同一个训练入口，便于在复制的工作区使用。

```bash
EXP="$PWD/experiments/pufferdrive"
RUN="$EXP/native_multiagent_ddr_v1_struct_enc_10m"
mkdir -p "$RUN"/{checkpoints,evaluations,logs} "$EXP"/native_multiagent_tdmpc2/build "$EXP"/native_multiagent_ddr_v1/build
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHDYNAMO_INLINE_INBUILT_NN_MODULES=1 LAZY_LEGACY_OP=0
python -u "$RUN/train.py"
python -u "$RUN/struct_results.py"
```

训练在 500k、1M、2M、5M、8M、10M 保存权重和运行 MPPI 评估，10M 另做 Actor-only。完整续训状态滚动保存在 `checkpoints/resume.pt`。同一路径再次启动训练会从该文件恢复。单独运行评估时，将待评估的权重放在该实验的对应步数路径，如 `checkpoints/step-10000000.pt`：

```bash
python -u "$RUN/train.py" --evaluate 10000000 mppi
python -u "$RUN/train.py" --evaluate 10000000 actor
```

完整迁移对照的入口在 [tdmpc2_migration_final_eval/run.sh](experiments/pufferdrive/tdmpc2_migration_final_eval/run.sh)。重算时需要对应的历史检查点、原始逐节点评估和训练统计记录。下方报告和图表可直接阅读。

## 最新实验结果

统一补评使用原 10M 权重，所有模型逐场景匹配目标车和初始状态。

| 模型 | 总到达 /256 | 目标外到达 /224 | 目标外无事故到达 /224 |
| --- | ---: | ---: | ---: |
| 结构化 TD-MPC2 MPPI | 176 | 144 | 86 |
| 结构化 TD-MPC2 Actor-only | 145 | 113 | 65 |
| 连续 PPO P1 | 147 | 115 | 85 |
| 扁平 TD-MPC2 MPPI | 115 | 83 | 47 |
| 扁平 TD-MPC2 Actor-only | 107 | 75 | 45 |
| 连续 PPO P0（LSTM） | 145 | 113 | 99 |

主对照为结构化 TD-MPC2 MPPI 与 P1。目标外无事故到达率差为 +0.45 个百分点，固定场景配对 Bootstrap 95% CI 为 [−5.36, +6.25]。统计基于 Seed 1。结构化 MPPI 的历史验证结果为总到达 173/256、目标外无事故到达 87/224，表中采用统一补评记录。[迁移报告](experiments/pufferdrive/tdmpc2_migration_final_eval/final_report.md) · [学习曲线](experiments/pufferdrive/tdmpc2_migration_final_eval/figures/learning_curves.png) · [配对统计](experiments/pufferdrive/tdmpc2_migration_final_eval/paired_bootstrap.json)

历史 SDC 实验的原生绑定仍可按原方式构建：

```bash
python tdmpc2/envs/build_pufferdrive.py "$PUFFERDRIVE_REPO"
```

## 历史 SDC 训练与评估

```bash
bash experiments/pufferdrive/migration_fixed/run-online-10m.sh 1
bash experiments/pufferdrive/migration_fixed/run-expert-10m.sh 1
```

纯在线组从空回放开始。专家初始化组在纯在线组完成后启动，先将 8,483 条 WOMD 路线的 686,839 个原生仿真转移写入回放，再按相同算法执行在线训练。初始化路线使用 Classic 动力学反推动作，经仿真器实际执行和筛选。

两组配置为 H=3、Seed 1、1,000 万在线步、16 场景并行、batch size 256、回放容量 100 万。每 10 万步保存权重和续训状态，每 50 万步在相同的 256 个固定场景上评估。用相同路径和配置重新运行相应脚本可从 `resume.pt` 恢复。 [纯在线配置](configs/pufferdrive/online-seed1.json) [专家初始化配置](configs/pufferdrive/expert-init-seed1.json) [验证场景编号](configs/pufferdrive/validation-map-ids.json)

评估指标和逐步动作保存在实验的 `evaluations/`。用已有权重单独评估时，指定原实验目录和对应模型文件。

```bash
RUN_DIR=experiments/pufferdrive/migration_fixed/h3-10000000-steps
WEIGHTS="$RUN_DIR/checkpoints/tdmpc2-seed-1/final.pt"
RUN_DIR="$RUN_DIR" WEIGHTS="$WEIGHTS" python - <<'PY'
import json, os, sys
from pathlib import Path
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path("tdmpc2").resolve()))
from common.parser import cfg_to_dataclass
from trainer.pufferdrive import BatchedTDMPC2, evaluate_agent, summary

run = Path(os.environ["RUN_DIR"])
cfg = cfg_to_dataclass(OmegaConf.load(run / "configs/tdmpc2-seed-1.json"))
ids = json.loads((run / "configs/validation-map-ids.json").read_text())
torch.set_float32_matmul_precision("high")
agent = BatchedTDMPC2(cfg, cfg.drive_envs)
agent.load(os.environ["WEIGHTS"])
print(json.dumps(summary(evaluate_agent(agent, cfg, ids)), indent=2))
PY
```

### 历史 SDC 源码

| 文件 | 职责 |
| --- | --- |
| [tdmpc2/tdmpc2.py](tdmpc2/tdmpc2.py)、[common/world_model.py](tdmpc2/common/world_model.py)、[common/buffer.py](tdmpc2/common/buffer.py) | TD-MPC2 网络、损失、策略、MPPI 和回放 |
| [envs/pufferdrive.py](tdmpc2/envs/pufferdrive.py)、[原生绑定](tdmpc2/envs/pufferdrive_native.c) | SDC 环境接口、批处理和终止标记 |
| [PufferDrive 2.0 实现](vendor/PufferDrive/pufferlib/ocean/drive/drive.h)、[回放补丁](tdmpc2/envs/pufferdrive_sdc.patch) | Classic 动力学、观测、动作、奖励和 WOMD 背景交通 |
| [trainer/pufferdrive.py](tdmpc2/trainer/pufferdrive.py)、[实验脚本](experiments/pufferdrive/migration_fixed) | 批量训练、固定场景评估、专家初始化、统计与视频生成 |

### 历史 SDC 实验结果

| 组别 | 评估步数 | 到达率 | 半径外无事故到达 | 碰撞率 | 出界率 | 平均回报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯在线，已完成 | 10,000,000 | 17.97% | 9/256 | 41.80% | 19.92% | -5.16 |
| 专家初始化，已暂停 | 7,500,000 | 16.80% | 5/256 | 44.14% | 18.75% | -4.94 |

专家初始化组在 7,624,832 步保存了模型、优化器、回放和续训状态。权重、数据、日志和完整评估保存在实验服务器。

上游文档与许可随附。 [TD-MPC2 原文档](README-TDMPC2.md) [PufferDrive 2.0](vendor/PufferDrive/README.md) [TD-MPC2 许可](LICENSE) [PufferDrive 许可](vendor/PufferDrive/LICENSE)

## Structured SPOWL-V1

结构化 TD-MPC2 增加了安全成本世界模型、增广拉格朗日策略更新、双约束 MPPI 和 Bootstrap 动作复核。使用原生多智能体 PufferDrive 2.0、DDR-v1 和冻结背景 PPO。

[实现与复现](experiments/pufferdrive/native_multiagent_spowl_ddr_v1_struct_enc_10m/README.md) · [10M 实验报告](experiments/pufferdrive/native_multiagent_spowl_ddr_v1_struct_enc_10m/REPORT.md)

## Phys-BPTT 与 Phys-Detached

在 Structured SPOWL-V1 上对照纯 SPOWL、三步物理反传和仅保留当步物理梯度的训练路径。三组使用同一个 10M 存档各续训 200K 步，并用同一 256 场景评估。

[代码、配置与复现](experiments/pufferdrive/native_multiagent_phys_bptt_spowl/README.md) · [Gate 1 / Gate 2 报告](experiments/pufferdrive/native_multiagent_phys_bptt_spowl/REPORT.md) · [B0 / B1 / B2 消融报告](experiments/pufferdrive/native_multiagent_phys_bptt_spowl/REPORT_B2_ABLATION.md)
