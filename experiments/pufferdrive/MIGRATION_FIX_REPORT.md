# TD-MPC2 迁移修复报告

在 PufferDrive **2.0** 提交 `02f1008c12f3920ba3cd076d5204b2747a8c5cb2` 和 TD-MPC2 提交 `332f19e4aba4bffe2dc736f45ea7f7bdc585903a` 上修复了背景交通回放。修复版以 `womd-sdc-replay-v2` 标记，Seed 1 已从随机初始化完成 100,000 步和 256 场景评估。正式实验需要用新版环境从零重训。 [PufferDrive 源码](https://github.com/Emerge-Lab/PufferDrive/blob/02f1008c12f3920ba3cd076d5204b2747a8c5cb2/pufferlib/ocean/drive/drive.h) [TD-MPC2 源码](https://github.com/nicklashansen/tdmpc2/tree/332f19e)

## 实质问题与修复

- **运动背景车在旧观测里速度恒为 0。** 旧适配器设置每场景一个策略槽，`set_active_agents()` 把 SDC 放在 `active_agent_indices[0]`，达到 `num_agents=1` 后把入选背景车设为专家回放。旧 `move_expert()` 更新位置和航向，速度从初始化起保持为 0。同一验证场景实测，旧邻车速度列全零，修复版观测到最高 9.93 m/s。配合同帧位置写入 WOMD 的速度和航向后，世界模型可用速度区分同一位置的静止车辆和接近车辆。 [运行记录](migration_audit/runtime.log)
- **旧回放丢失晚入场、重新出现和超出物理对象上限的交通参与者。** 旧代码从第 0 帧有效的参与者中最多选 31 个作背景。背景对象第一次无效后被永久跳过。新版按整段轨迹选取所有有有效帧的车辆、行人和骑车者，在每帧更新有效性后参与碰撞检测，观测仍按原顺序填充至多 31 个 50 m 内邻居。验证地图 `map_001.bin` 的 SDC 原始轨迹索引为 240，同场景的 240 个背景对象与 WOMD 对齐了全部 91 帧，其中 137 个晚入场，152 个曾消失后重现。旧观测和碰撞检测因此可能漏掉实际横穿、并线或重新出现的交通。 [C 补丁](../../tdmpc2/envs/pufferdrive_sdc.patch) [原生绑定](../../tdmpc2/envs/pufferdrive_native.c) [运行记录](migration_audit/runtime.log)
- **旧单环境工厂绕过了 TensorWrapper。** `reset()` 返回 NumPy 数组，直接走官方单环境 `agent.act()` 会在张量调用处失败。已接上 TensorWrapper，转换 CPU 或 CUDA 动作，并返回无额外批维的 `float32[1121]`、独立的 SDC 奖励、`done`、`success` 和真正的 `terminated` 标签。历史批量训练直接使用独立 C 槽，每槽只对应一个场景和一个 SDC，因此不经过这条有问题的单环境路径，也不依赖官方多智能体向量层的 `agent_offsets`。 [工厂入口](../../tdmpc2/envs/__init__.py) [环境适配器](../../tdmpc2/envs/pufferdrive.py) [TensorWrapper](../../tdmpc2/envs/wrappers/tensor.py)
- **目标步覆盖了 C 层累计回报，旧批量评估还会推进已结束的槽。** 原生日志在到达时用 +1 覆盖整回合累计值，旧 TD-MPC2 的训练和最终逐场景评估直接累加单步奖励，旧报告的 −4.65 仍是旧环境的真实累加回报。现只替换到达当步对累计值的贡献，并记录实际计入回报的碰撞、出界和平滑项。评估只推进未完成的场景，按固定种子独立运行。训练日志分别记录 GPU 规划时间和动作返回的墙钟时间。 [C 补丁](../../tdmpc2/envs/pufferdrive_sdc.patch) [训练和评估入口](../../tdmpc2/trainer/pufferdrive.py)

## 迁移边界和训练配置

- **终止和回放。** 历史批量适配器已有 `GOAL_STOP`、超时先输出末帧、Python 拷贝后逐槽换图。核对了这一链路，没有把历史 auto-reset 后的观测误判为旧损失的原因。新版禁止继续推进已结束的槽。首次到达为 `terminated`，90 个决策步后的超时为 `truncated`，第 90 帧和第 0 帧已实测分离。回放存实际执行的裁剪动作，记作 `[o₀, 占位], [o₁, a₀, r₀, terminated₀, truncated₀], …`，官方 `_prepare_batch` 取 `[1:]` 对齐动作和奖励，只用真正终止掩码屏蔽 bootstrap。测试回放环覆盖后的 128 个窗口均保持单一回合和相邻时间索引。官方严格采样要求至少 H 个转移，低于 H 的回合无法为完整窗口提供样本。 [运行记录](migration_audit/runtime.log) [官方回放实现](https://github.com/nicklashansen/tdmpc2/blob/332f19e/tdmpc2/common/buffer.py)
- **动作和观测。** 每个动作 `[加速度, 转向]` 仅在 C 层按 4 m/s² 和 1 rad 缩放一次，`dt=0.1 s`，每个动作推进一帧。实测纵向动作 −1 和 +1 相对零加速度使速度分别变动 −0.40 和 +0.40 m/s，转向 −0.25 和 +0.25 时航向改变 −0.0350 和 +0.0350 rad。输入为 8 个自车特征、31×7 个邻居特征和 128×7 个道路特征。自车含局部目标、带符号速度、宽长、碰撞位、重生位和类型，邻居含局部相对位置、宽长、相对航向的余弦与正弦和自身带符号速度，道路含局部线段中点、尺寸、方向和类型。保留原生缩放与零填充。例如邻居距离坐标以 0.02 缩放，速度除以 100，道路类别使用原生枚举偏移。 [运行记录](migration_audit/runtime.log) [仿真器文档](https://emerge-lab.github.io/PufferDrive/simulator.html)
- **奖励。** 每步直接使用该 SDC 的 C 层回报。到达阈值 2 m，首次到达回报 +1，目标步保持原生的奖励覆盖顺序，重生奖励 +0.25 在 `GOAL_STOP` 下不触发。碰撞、驶出道路各为 −0.5，使用原生道路边缘几何及碰撞判定，每步至多计其中一项，持续接触可跨步重复计费。保留 Classic 平滑项 `−0.0002 × ‖Δv‖ / dt`。碰撞与出界均继续行驶，DNF 表示既未到达也无碰撞、无出界，超时率另计。新版 256 场景中原生累计与逐步求和最大差约 `1.08e−5`。 [评估明细](migration_fixed/h3-100000-steps/evaluations/tdmpc2-seed-1.json) [评估文档](https://emerge-lab.github.io/PufferDrive/evaluation.html)
- **TD-MPC2。** 正式配置保留 episodic、H=3、6 次 MPPI 迭代、512 候选、64 精英、24 条策略先验轨迹，latent 和 MLP 均为 512，5 个 Q、EMA `tau=0.01`、`gamma=0.95`，奖励和价值均为 101 个 symlog bins，范围 `[-10,10]`。保留官方 Encoder、SimNorm、状态和动作拼接、损失时序、下一状态 TD target 和 prior 更新。固定 RNG 下单槽批量 MPPI 与官方单环境规划一致，重开槽的 warm-start 与其他槽隔离。实测 CUDA Graph 更新了在线 Q 和 prior，抽测 Q 的 EMA 最大误差为 0。训练 batch 为 256，随机采样前 1,000 步，正式回放容量 1,000,000 行，本轮实际容量按训练预算为 100,000 行。 [配置](migration_fixed/h3-100000-steps/configs/tdmpc2-seed-1.json) [运行记录](migration_audit/runtime.log) [TD-MPC2 论文](https://arxiv.org/html/2310.16828v2)
- **数据。** 核对训练和验证各 10,000 个 WOMD 二进制场景，场景 ID 无交集。从原始 JSON 对照了 48 个训练场景、302 个验证场景，后者覆盖全部 256 个固定评估场景。未发现坐标、速度、航向和有效位的转换丢失。训练集中 9,908 个场景有晚入场背景对象，6,648 个场景的有效背景轨迹数超过旧上限。旧 Seed 1 中 131,522 条回合日志的 ID 与对应二进制一致，覆盖 9,999 张训练图，单图最多 32 回合。修复版按回合逐槽从同一训练集抽图，达到目标或时间上限后才替换，未走官方向量层的 `resample_frequency`。原始数据转换保持原样，运行时补全回放集合并去掉二进制场景 ID 尾部的空字节。 [数据核对结果](migration_audit/womd-data.json) [验证场景清单](migration_fixed/h3-100000-steps/configs/validation-map-ids.json)

## 实测结果及旧结果适用范围

修复版 H=3、Seed 1 使用一张 RTX PRO 6000 Blackwell、16 个独立 SDC 槽和 8 个仿真线程，从零完成 **100,000 个有效环境步和 100,000 次更新**。到最终保存用时 479.7 秒，平均 208.5 SPS，日志区间 SPS 中位数 255.0。完成 1,313 个训练回合，覆盖 1,236 张训练图。256 场景使用与旧实验完全相同的地图 ID。 [训练日志](migration_fixed/h3-100000-steps/logs/tdmpc2-seed-1.log) [损失与吞吐](migration_fixed/h3-100000-steps/logs/tdmpc2-seed-1.jsonl) [最终 checkpoint](migration_fixed/h3-100000-steps/checkpoints/tdmpc2-seed-1/final.pt)

| 指标 | 旧环境 Seed 1，1,000 万步 | 修复版 Seed 1，10 万步 |
| --- | ---: | ---: |
| 到达率 | 17.19%（44/256） | 14.06%（36/256） |
| 碰撞率 | 38.28% | 50.00% |
| 驶出道路率 | 19.53% | 66.41% |
| DNF | 37.50% | 7.42% |
| 平均回合回报 | −4.65 | −9.81 |
| 平均回合长度 | 76.39 步 | 78.32 步 |
| 平均速度 | 2.51 m/s | 5.19 m/s |

两组各有 32 个在开局已进入 2 m 目标半径、一步到达的场景。旧版 256 场景中，无碰撞且无出界的 133 个场景平均回报 +0.21，仅碰撞的 73 个平均 −9.85，仅出界的 25 个平均 −8.12，两类事件都有的 25 个平均 −11.86。负回报主要出现在碰撞或出界回合，两类问题都存在。新版均值的原生分解为目标 +0.141、碰撞 −5.061、出界 −4.621、平滑 −0.269。两次运行的预算和交通回放语义均不同，修复对最终驾驶表现的贡献需要通过同预算、多种子重训测量。 [旧评估](evaluations/tdmpc2-seed-1.json) [新评估](migration_fixed/h3-100000-steps/evaluations/tdmpc2-seed-1.json)

旧 Seed 1 的权重、日志和评估已保留。旧 Seed 2 在 **5,314,544** 步保存了模型、优化器和已完成回合的回放状态，旧 Seed 3 和匹配 PPO 的自动队列已停用。旧权重只代表旧交通语义下的历史结果。独立的 PufferDrive 2.0 官方 PPO 训练走原仓库环境，可按它自己的官方协议查阅。正式的 TD-MPC2 和同环境 PPO 对照需使用修复版环境与新权重。 [旧 Seed 1 权重](checkpoints/tdmpc2-seed-1/final.pt) [旧 Seed 2 暂停点](checkpoints/tdmpc2-seed-2/resume.pt) [作业日志](logs/run.log) [官方 PPO 报告](/home/liangshuang/pufferdrive/experiments/ppo_baseline/PPO_BASELINE_REPORT.md)

## 可复现命令

运行脚本从固定 PufferDrive 2.0 源码构建 TD-MPC2 私有扩展。目录名包含时域和步数，各 seed 分别保存配置、日志、回放和权重。H=3 用于保留官方参考。H=10 可用作驾驶任务的对照配置，显式窗口从 0.3 秒增加到 1.0 秒。以 10 m/s、最大 4 m/s² 制动为例，理想停车需约 2.5 秒、12.5 米。H=10 能覆盖更多交互过程，完整制动仍依赖更远期价值预测。H=10 的性能待实测。正式训练按本次要求留待决定。 [构建脚本](../../tdmpc2/envs/build_pufferdrive.py) [训练脚本](migration_fixed/run.sh)

```bash
cd /home/liangshuang/tdmpc2

# 已执行的审计训练
bash experiments/pufferdrive/migration_fixed/run.sh h3 100000 1

# 正式参考与驾驶时域对照，按所选配置分别启动
bash experiments/pufferdrive/migration_fixed/run.sh h3 10000000 1
bash experiments/pufferdrive/migration_fixed/run.sh h10 10000000 1
```
