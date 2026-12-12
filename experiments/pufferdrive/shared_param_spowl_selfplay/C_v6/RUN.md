# C_v6 运行与恢复

在本目录执行 `./run.sh`。默认单卡串行执行 Global 和 Deadline。每条路线独立进行 10,000 个随机探索世界步，再进行 200,000 次更新。第 50、100、150、200 千次更新各冻结一次模型，以独立进程运行固定集全车评估。两条路线完成后再运行 200K 的偏好、规划和跨场景评估，最后执行 CPU 统计与绘图。点击 [配置](configs/experiment.json) 和 [配对协议](configs/analysis_protocol.json) 可核对口径。

- 训练机使用项目 `.venv` 和现有 PufferDrive 原生依赖。C_v6 的独立 C 动态库生成在 `build/native/`。资源链接指向已有官方环境。
- 训练状态保存在每条路线的 `checkpoints/`，此目录链接到数据盘。滚动 `resume.pt` 通过同目录临时文件原子替换。100K 完整状态通过独立硬链接 `resume_100k.pt` 保留，之后替换滚动存档不会覆盖它。轻量评估权重为 `step-xxxxxxxx.pt`。
- 用 `python3 -B status.py` 只读查看进度。正常中断时可向具体 `train.py` 子进程发送 SIGTERM，它在处理完整个向量批次后保存退出。SIGUSR1 仅保存。重新运行 `./run.sh` 会加载当前路线的完整快照并跳过完成的节点。异常中断时，快照之后未提交的日志尾段在本路线单独归档。
- 单独恢复未完成路线可在相同环境中用 `python -B train.py --route Global` 或 `python -B train.py --route Deadline`。仅用轻量权重运行评估时可参考 `pipeline.py` 的 evaluate 调用。原固定集和历史独立集中的 PPO 使用 C_v5 归档数据，新增场景才调用 PPO。历史 C_v4 固定集补采一次缺失的逐帧信息，成绩使用原始档案。
- 已完成节点的输出不可跨路线、模式、场景清单或权重复用。`logs/run.log`、`logs/errors.log` 记录后台输出。分析入口为 `frame_diagnostics.py`、`telemetry.py`、`postprocess.py`。
