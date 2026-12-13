# C_v7 运行与恢复

在训练机本目录执行 `./run.sh`，按 D、C、B、A、R、S 单卡串行运行。可用另一低优先级进程运行 `./run.sh mechanisms.py`，在指定权重生成后复评、计算真实动作排序和任务校准。主进程结束训练后调用 `finish.py`，等待独立评估结束或补齐未完成项，然后汇总。执行 `python3 -B status.py` 只读查看进度。

- 延用本机 TD-MPC2 的 .venv、PufferDrive 2.0、C_v6 原生桥接代码和 10,000 个训练场景。本轮使用独立构建、数据盘存档与缓存。各组 checkpoints 链接到 /mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/C_v7 下对应组的 checkpoints 目录。
- `./run.sh train.py --group D` 单独恢复指定组。向对应训练进程发 SIGUSR1 请求在当前 16 次更新结束后保存，SIGTERM 请求保存后退出。中断后重新运行主入口，自动跳过已完成组。恢复到本组滚动 resume.pt，独立保留 A 至 D 的 resume_100k.pt，C 和 D 的 resume_200k.pt 及各组最终 resume.pt。R 和 S 首次启动只读加载 C_v6 Global 100K。
- `./run.sh evaluate.py --group D --step 200000` 使用精确更新节点权重。75K、125K 等先在内层保存，再到向量批末评估。完整快照可能比轻量权重晚 8 次更新。独立评估进程使用统一确定性默认 Actor。
- `./run.sh finish.py` 复用已有评估并汇总。配对单位、距离层与固定对照在 [分析协议](configs/analysis_protocol.json)，各组实际配置在各自的 configs/resolved.json。初始复评名单已冻结，请直接复用。
