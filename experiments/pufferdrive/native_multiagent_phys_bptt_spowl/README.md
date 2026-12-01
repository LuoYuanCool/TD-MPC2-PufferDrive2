# Phys-BPTT 与 Phys-Detached

这组实验在 Structured SPOWL-V1 上加入 SuperMimic 风格的短视野物理梯度。B0 是原 SPOWL 续训对照。B1 保留三步物理展开的步间梯度。B2 在每一步后分离重构观测和上一拍动作，保留当步 Reward、GeoRisk、Comfort 对动作的梯度。三组均从同一份 10M SPOWL 完整存档续训 200K 目标车环境步。

| 内容 | 入口 |
| --- | --- |
| 可微 Classic 动力学、观测重构和物理代价 | [phys_world_model.py](phys_world_model.py) |
| 冻结 Encoder 参数的 Actor 梯度和 B1/B2 开关 | [phys_bptt_agent.py](phys_bptt_agent.py) |
| Gate 1 校准、真实分支和验收 | [calibrate.py](calibrate.py) · [gradient_gate.py](gradient_gate.py) · [gate_report.py](gate_report.py) |
| Gate 2 烟测、B0/B1 续训和统一评估 | [run.sh](run.sh) · [continue_training.py](continue_training.py) · [evaluate_continuations.py](evaluate_continuations.py) |
| B2 续训、32 批梯度诊断和配对分析 | [run_b2_ablation.sh](run_b2_ablation.sh) · [temporal_ablation.py](temporal_ablation.py) · [paired_b012.py](paired_b012.py) |

实际配置和记录见 [冻结物理参数](configs/calibrated_phys_params.json)、[Actor 训练配置](configs/bptt_training.json)、[Gate 1 验收](results/gate1_summary.json)、[Gate 2 报告](REPORT.md) 和 [B2 消融报告](REPORT_B2_ABLATION.md)。三组逐场景评估放在各自的 `evaluations/`，汇总与区间见 [B0/B1](results/paired_200k_summary.json) 和 [B0/B1/B2](results/paired_b012_summary.json)。[续训状态与梯度诊断](results/continuation_diagnostics.json) 记录了实际恢复项及训练统计。

固定 224 个目标外场景上，Actor-only 无事故到达为 B0 61、B1 74、B2 76。B2 相对 B0 的差值为 +6.70 个百分点，单 Seed 场景配对 95% CI 为 [+1.34, +12.05]。B1 − B2 区间覆盖零。三组在该指标上均低于 SPOWL 10M 起点的 89 个。

## 重跑前准备

环境、地图和冻结背景 PPO 按[仓库根目录说明](../../../README.md)布置。续训需要原 Structured SPOWL 的 `checkpoints/resume.pt`，B2 还需要 B1 的最终权重核对训练配置。Gate 1 复用[梯度诊断](../native_multiagent_spowl_ddr_v1_struct_enc_10m/gradient_diagnostics/REPORT.md)的验证锚点。重建原生分支输入时，需要 SPOWL 的 10M 权重和验证地图，运行该目录的 `collect.py` 前先准备其 `raw/` 目录。

完整重跑时使用独立实验工作副本，保存或移出已有完成标记和结果，再运行相应的脚本。已有报告可直接阅读。代码中的服务器路径提供了实际运行记录，迁移时按本地环境配置。模型权重、回放、原始观测数组和训练 JSONL 保存在实验服务器。重算配对报告中的继续训练诊断需要原训练 JSONL。
