# C_v8 训练与恢复

在训练机本目录运行 `./run.sh`。入口 `pipeline.py` 在未完成短测时执行 `short_test.py`，随后在一张卡上按照 R、E、A、B、C 的顺序运行。前四组各从 C_v7-D 的 200K 存档续训 100K，C 从空池训练 300K。共 700K 次新增正式更新。原实验仅作为输入。

- 使用本机 TD-MPC2 的 .venv、PufferDrive 2.0 原生环境、C_v6 桥接、10,000 张训练地图。编译缓存和大文件位于 `/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/C_v8`，通过本目录的 logs、artifacts、各组 checkpoints 和 logs 链接访问。
- `python3 -B status.py` 查看队列。`./run.sh train.py --group R` 可单独恢复指定组。训练进程接收 SIGUSR1 后在当前向量批结束时保存，接收 SIGTERM 后保存并退出。重启主入口可跳过已完成组，优先恢复本组滚动 `resume.pt`。所有里程碑在更新循环内精确取权重，完整恢复存档位于批边界。C 的 100K、200K 另有独立恢复文件，所有组的 300K 完整状态留在 `resume.pt`。
- 训练中的评估使用独立进程，不改变训练 RNG。每个固定节点只用本组的同一步轻量权重。前四组 200K 复用 D0。两套额外复评集和 256 固定集分别写到独立目录。T1 至 T3 的 D0 补评入口为 `./run.sh evaluate_extra.py --group D0`。待 D0 的 275K 输入保存后，`./run.sh secondary.py` 可在训练主进程之外依次处理已结束的分支。T7 使用同一批 D0@275K 真实输入。
- T4 至 T6 先运行 `./run.sh interventions.py --stage history` 再运行 `./run.sh interventions.py --stage d0`，固定首生状态与公共随机流。训练完成时主进程自动调用 `finish.py` 补齐新模型的复评、原生分支、配对统计与图表。仅需汇总已生成的数据时，可分别执行 `analysis_cv8.py`、`telemetry_cv8.py`、`intervention_stats.py`、`t7_analysis.py`、`analysis_t123.py`，最后执行 `report_cv8.py`。上述 Python 脚本均通过 `./run.sh 脚本名` 运行。
- `configs/experiment.json` 固定训练参数，`configs/driving_analysis.json` 和 `configs/interventions.json` 给出比较规则。单 Seed 结果按完整场景配对重采样。共享场景中的不同车辆、状态和候选动作不独立抽样。
