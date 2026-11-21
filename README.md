# TD-MPC2 on PufferDrive 2.0

本项目将原版 TD-MPC2 用于 PufferDrive 2.0 的连续驾驶。每个 WOMD 场景只控制自车（SDC），背景交通按日志回放。实验沿用 TD-MPC2 的世界模型、损失和 MPPI，以及 PufferDrive 的 Classic 车辆动力学和原生奖励。

## 安装与数据

服务器实验使用 Linux x86-64、Python 3.10、CUDA 12.8 和单张 RTX PRO 6000 Blackwell。编译需要 C/C++ 工具链、`patch`、X11/OpenGL 开发库。视频渲染使用 FFmpeg 和 Xvfb。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-pufferdrive.txt
export PUFFERDRIVE_REPO="$PWD/vendor/PufferDrive"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
(cd "$PUFFERDRIVE_REPO" && python -m pip install --no-build-isolation -e . && python setup.py build_ext --inplace --force)
python tdmpc2/envs/build_pufferdrive.py "$PUFFERDRIVE_REPO"
```

分别准备 10,000 个 WOMD 训练场景和验证场景。将已转换的 `map_*.bin` 放到 `$PUFFERDRIVE_REPO/resources/drive/binaries/training` 和 `validation`。PufferDrive 转换工具和上游依赖文件随项目提供。 [数据准备说明](vendor/PufferDrive/README.md#dataset) [WOMD 转换脚本](vendor/PufferDrive/data_utils/womd/post_processing.py)

## 训练与评估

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

## 主要源码

| 文件 | 职责 |
| --- | --- |
| [tdmpc2/tdmpc2.py](tdmpc2/tdmpc2.py)、[common/world_model.py](tdmpc2/common/world_model.py)、[common/buffer.py](tdmpc2/common/buffer.py) | TD-MPC2 网络、损失、策略、MPPI 和回放 |
| [envs/pufferdrive.py](tdmpc2/envs/pufferdrive.py)、[原生绑定](tdmpc2/envs/pufferdrive_native.c) | SDC 环境接口、批处理和终止标记 |
| [PufferDrive 2.0 实现](vendor/PufferDrive/pufferlib/ocean/drive/drive.h)、[回放补丁](tdmpc2/envs/pufferdrive_sdc.patch) | Classic 动力学、观测、动作、奖励和 WOMD 背景交通 |
| [trainer/pufferdrive.py](tdmpc2/trainer/pufferdrive.py)、[实验脚本](experiments/pufferdrive/migration_fixed) | 批量训练、固定场景评估、专家初始化、统计与视频生成 |

## 实验结果

| 组别 | 评估步数 | 到达率 | 半径外无事故到达 | 碰撞率 | 出界率 | 平均回报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯在线，已完成 | 10,000,000 | 17.97% | 9/256 | 41.80% | 19.92% | -5.16 |
| 专家初始化，已暂停 | 7,500,000 | 16.80% | 5/256 | 44.14% | 18.75% | -4.94 |

专家初始化组在 7,624,832 步保存了模型、优化器、回放和续训状态。权重、数据、日志和完整评估保存在实验服务器。

上游文档与许可随附。 [TD-MPC2 原文档](README-TDMPC2.md) [PufferDrive 2.0](vendor/PufferDrive/README.md) [TD-MPC2 许可](LICENSE) [PufferDrive 许可](vendor/PufferDrive/LICENSE)
