# PufferDrive 官方 PPO 基线实验

在单张 RTX PRO 6000 Blackwell 上完成官方 Waymo 配置的一轮训练。最终权重累计使用 **2,000,158,720** 智能体步，完成 **3,815** 次更新。每次以完整批次更新，最后一个批次跨过 20 亿步预算。

## 训练配置

- PufferDrive 2.0，`Emerge-Lab/PufferDrive` 的 `2.0` 分支，提交 `02f1008c12f3920ba3cd076d5204b2747a8c5cb2`。PyTorch `2.7.1+cu128`，CUDA `12.8`。 [官方源码](https://github.com/Emerge-Lab/PufferDrive/tree/02f1008c12f3920ba3cd076d5204b2747a8c5cb2)
- 使用 `drive.ini` 默认的 Drive 策略，包含自车、道路和邻车编码器，64 维输入嵌入、256 维共享隐藏层和 256 维 LSTM。经典车辆动力学，91 个离散动作，环境上限 91 步。
- 官方训练预算 2,000,000,000 步，环境种子设定 42。每批 524,288 步，minibatch 32,768，rollout 32 步，每更新训练 1 轮。优化器为默认 `muon`，初始学习率 0.003，γ=0.98，GAE λ=0.95，PPO clip=0.2，熵系数 0.005，价值损失系数 2。
- 到达、重生后到达、碰撞与驶出道路奖励分别为 +1、+0.25、-0.5 和 -0.5。训练期间保留官方定期自博弈评估，关闭其视频渲染。训练标量保存在 W&B `0.23.1` 离线记录和本地 JSONL。 [执行配置](logs/resolved-config.json)
- 使用官方 WOMD 的 10,000 个训练场景。评估从独立验证集的 10,000 个场景采样。两个数据集均使用仓库的转换器生成二进制场景。 [训练集](https://huggingface.co/datasets/daphne-cornelisse/pufferdrive_womd_train) [验证集](https://huggingface.co/datasets/daphne-cornelisse/pufferdrive_womd_val)

## 用时与学习曲线

- GPU 与驱动记录为 `NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 580.95.05, 97887 MiB`。官方并行配置为 16 个 worker，16 个向量环境，每环境 1,024 个智能体槽位。
- 训练至最后一次更新耗时 67.87 分钟，平均吞吐量 **491,186 SPS**。训练程序从启动至正常退出耗时 68.18 分钟，含初始化和官方末尾的额外采样。有效训练步数以优化器 checkpoint 的计数为准。
- 前后各 10% 有效日志的平均 Episode Reward 分别为 0.4485 和 1.0671，平均目标完成率分别为 86.08% 和 99.90%。回合奖励在约两亿步后趋于平稳，价值损失在训练前期快速下降。图中浅线为实际日志，深线为最近 25 条日志的均值。 [训练曲线](figures/training-curves.png) [标量数据](logs/training-metrics.csv) [完整日志](logs/training.log)
- 最终权重为 [`checkpoints/puffer_drive_n03k555g.pt`](checkpoints/puffer_drive_n03k555g.pt)，周期权重和优化器状态保存在同一实验目录。

## 验证集评估

使用官方 `Evaluator` 的 self-play 协议，在 100 个批次中采样到 894 个不同的验证场景，共汇总 6,400 个智能体回合。比率按官方计数汇总。 [原始结果](evaluations/self-play.json)

| 指标 | 结果 |
| --- | ---: |
| 平均 Episode Reward | 1.1061 |
| 目标到达率 | 99.67% |
| 碰撞率 | 2.17% |
| 驶出道路率 | 1.03% |
| 超时未完成率，官方 DNF 口径 | 0.20% |
| 平均 Episode Length | 90.00 步 |
| 受控车辆平均行驶速度 | 12.73 m/s |
| 官方综合成功率 | 99.38% |

DNF 统计回合结束时未完成全部目标且无碰撞、无驶出道路的回合。训练允许提前终止，自博弈评估以固定时长推进。平均车速按车辆的逐步自车观测汇总，包含零速观测。 [驾驶视频](evaluations/driving.mp4)

官方 WOSAC 评估使用 32 次轨迹采样配置，采样到 68 个不同场景。经官方筛选和去重后，汇总 61 个不同场景，Realism meta-score 为 **0.6824**。 [WOSAC 结果](evaluations/wosac.json) [评估文档](https://emerge-lab.github.io/PufferDrive/evaluation.html)

## 官方参考

PufferDrive 2.0 发布说明给出的单卡 RTX 4080 吞吐量是约 320,000 SPS，并描述了在 10,000 个 Waymo 场景上约 15 分钟的训练结果。公开说明未给出与本报告相同的 checkpoint、验证场景抽样和评估口径下的指标，因此这些数据只能作为训练规模和吞吐量的参考。 [PufferDrive 2.0 发布说明](https://emerge-lab.github.io/PufferDrive/pufferdrive-2.0.html)
