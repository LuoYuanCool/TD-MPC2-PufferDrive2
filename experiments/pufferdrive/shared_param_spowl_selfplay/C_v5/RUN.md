# C_v5 运行与恢复

在本目录运行 `./run.sh`。队列顺序为 C_v4@200K 基准、公共前缀、B、A、C、最佳模型偏好/规划对照、独立场景复评和报告。每个分支的评估使用其保存的里程碑权重，在独立进程中调用确定性评估。公共前缀的 50K、100K 结果同时用于 A 和 B 的学习曲线。

训练机使用 `/home/liangshuang/tdmpc2/.venv/bin/python` 和原生 PufferDrive 资源链接 `resources/`。独立滚动存档通过 `{prefix,B,A,C}/checkpoints/` 映射到训练机数据盘。若训练进程中断，可再次执行 `./run.sh`，训练器会从所在分支完整存档恢复。用 SIGTERM 通知实际 train.py 子进程会触发其正常保存。公共 100K 完整存档为 `prefix/checkpoints/resume_100k.pt`。训练日志包含正式步数、全车转移数与 Replay 提交数。当前队列任务见 `logs/current_stage`，队列输出在 `logs/run.log`。

`python cv5_report.py baseline` 汇总历史六轨结果，`select` 在全部里程碑评估后冻结最佳 Actor，`final` 根据已保存的闭环结果再生成报告。核心配对使用场景和车辆 ID，以场景为重采样单位。选择与统计口径见 `configs/analysis_protocol.json`，独立验证清单见 `configs/independent_validation.json`。
