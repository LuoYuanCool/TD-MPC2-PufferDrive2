# Structured SPOWL-V1

该实验复用原生多智能体 PufferDrive 2.0、结构化 TD-MPC2 Encoder、DDR-v1 和冻结的背景 PPO。目标车使用 2 维连续动作。碰撞与出界分别由原生 Event 1、2 编码，各计一步单位 Cost。

- `cost_budget.py` 只读结构化基线的 10M Replay，使用原采样器的 Episode、窗口和窗口内位置权重精确求期望。
- `spowl_agent.py` 新增共享潜变量的即时成本和成本价值集成、目标成本价值和 Actor 约束。
- `spowl_planning.py` 实现有终止门控的双阈值筛选、有限先验回退与动作级 Bootstrap。
- `train.py` 从 Seed 1 独立初始化。正式训练按 16 个环境批量采集，每个目标车转移对应一次更新。
- `evaluate.py` 在固定 256 场景上运行 Actor-only、Reward MPPI、Full SPOWL。
- `report.py` 汇总学习曲线、三种模式、原始结构化基线与逐场景比较。

沿用仓库根目录的原生多智能体依赖及地图布局，提供同一份冻结 PPO 权重。运行 `CUDA_VISIBLE_DEVICES=0 bash run.sh`，会经过测试、独立烟测、正式训练、评估和报告。重启同一命令会从本实验的滚动 `checkpoints/resume.pt` 续训。配置中的 Cost Limit 为 **0.2987392118022703**，训练与评估的成本折扣均为 **0.997**。历史 Reward Replay 只用于校准此数值。服务器数据与权重按根目录说明提供。

规划日志中的 `improvement` 统计满足双约束的候选数量。每次更新 MPPI 均值和方差时最多使用其中 64 个精英，先验回退和非有限候选另外记录。

参考 [SPOWL 论文](https://arxiv.org/abs/2506.04828) 与 [官方实现](https://github.com/AIRI-Institute/SPOWL)。
