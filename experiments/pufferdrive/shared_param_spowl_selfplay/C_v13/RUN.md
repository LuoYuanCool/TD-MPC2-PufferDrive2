# C_v13 运行与恢复

所有命令均在 `experiments/pufferdrive/shared_param_spowl_selfplay/C_v13` 下执行。代码、配置、分析和编译缓存位于本目录，日志、精确权重、完整续训点、逐车评估和复评指向 `/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/C_v13`。启动时数据盘剩余约 5.5 TiB，按已完成旧曲线每组权重约 16 GiB，六组合计约 96 GiB，另需评估、日志和写入临时空间。沿用已有资源目录和原生头文件，只读使用。

## 队列

后台会话为 `cv13_wait`。先查看 `logs/state.json`、`logs/watch.pid`、`logs/active.json`、`logs/jobs.jsonl`、`logs/watch.log` 与 `logs/pipeline.log`。状态记录每 30 秒更新，晨报在状态变化、评估完成或约五分钟后更新。外层等待、GPU 短测、热身与正式训练分别记录。只有实际更新号才计入正式进度。正在执行子进程时勿另行启动队列。

等待器用独占文件锁防重，核对旧队列十个完成标志均为 300K、原调度锁释放、原汇总完成日志。核对指定 GPU 0 的 UUID，连续两次确认无计算 PID，显存占用低于 1 GiB 且利用率低于 10%。旧任务异常中断时继续等待。通过 `reports/cpu_pass.json` 和 `READY` 后自动执行一次独立 GPU 短测，成功写入 `reports/short_test.json`，随后按 D1 → B1 → B2 → D2 → D3 → B3 串行执行，跳过已完成组。结束时重新核对 192 个固定集组次、12 次复评、900 条训练诊断以及共同状态和配对统计，最后写入 `reports/finished.json`。

仅在等待器确已退出、原子进程也未在运行且仍有未完成任务时，恢复同一队列的命令为

```bash
tmux new-session -d -s cv13_wait -c "$PWD" ./launch.sh
```

等待器在子进程失败时保留现场。先在日志中定位并修复错误，确认算法及预算不变，再执行 `touch logs/retry` 恢复失败任务。若为正常运行，勿写这个标志。恢复由 `train.py` 校验实验、组、种子、配置和折扣。只读同组 `checkpoints/resume.pt`，恢复模型和目标网络、优化器、Replay、模拟器、采集器、读出、监督队列、PID、尺度与随机流。超出已提交日志偏移的尾部另存为 uncommitted。缺失的已到期评估在续训前补跑。

## 数据和分析

每组 `configs/resolved.json` 与 `configs/warmup.json` 记录生效设置和热身。`checkpoints/step-00005000.pt` 为第 5,000 次更新权重，同一向量边界完整状态对应 5,008 次更新。除滚动续训点外，保留 `resume-00100000.pt`、`resume-00200000.pt` 和 `resume-00300000.pt`。`logs/milestones.jsonl` 记录权重时钟，`logs/last_boundary.json` 记录最近已提交边界。固定集位于组内 `evaluations/更新号`，复评位于 `independent/组名/300000` 和 `fresh/组名/300000`。以 `default_actor.json` 写入为评估完成标志。

`alignment.csv` 对照 0K 非 meta 模型张量、去除计时的热身统计和读出初值信息、五个采样点的 episode 与世界时钟。采样索引相同不能证明状态和参数轨迹相同。两版同种子和各版 B/D 分列。`prefix.csv` 另列早期结局差异。

以下 CPU 命令固定低优先级、两线程并屏蔽 GPU。独立计算可分别复跑。最后一条在分析锁内读取已完成数据并刷新所有汇总，未完成的对照保留 NA。

```bash
./cpu.sh cpu_test.py
./cpu.sh offline.py
./cpu.sh post.py finish
```

`T1_boundaries.csv` 给出边界方向，`T1_updates.csv` 与 `T2_updates.csv` 为逐批原表，`T12_checks.csv` 为复算核验。`gradient_metrics.csv` 只含 C_v13 实际更新，`common_states.csv` 和 `common_pairs.csv` 只含冻结模型对照。正式驾驶指标仅从固定集和两套复评归档获取，见 `learning_curve.csv`、`paired.csv`、`last_five.csv` 和 `vehicle_changes.csv`。原 C_v12 预注册结论不改。
