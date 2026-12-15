# C_v11 运行与恢复

在训练机的 `/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/C_v11` 下执行。复用项目原有 Python 环境和原生地图。需要一张 CUDA 卡与约 40 GiB 可用空间。仅使用本目录内的编译缓存。

```bash
tmux new-session -d -s cv11_seed1 -c "$PWD" ./launch.sh
tail -n 15 logs/pipeline.log
```

队列默认选择 GPU 0，尊重已指定的 CUDA_VISIBLE_DEVICES。依次执行公共读出、短测、公共 250K 闭环，随后按 R、D、A、B、C 各自训练 50K 并评估。训练过程中不做在线规划。后台串行执行，队列锁与分组锁防止重复启动。不要在旧进程仍运行时启动第二份。

- 控制训练进程时，以 `ps -eo pid,ppid,args` 确认本目录的 `train.py --group` 子进程。SIGUSR1 请求在下一次向量批结束时保存。SIGTERM 请求在同一边界保存并退出。请等待写盘结束。
- 队列停止后重用上方启动命令，已完成的分支自动跳过，每组优先读取本组 `checkpoints/resume.pt`。首次启动只读 `../C_v10/shared/checkpoints/resume_250k.pt`，各组始终应用 V10-I 隔离规则。初始公共读出仅供 A–D 使用，恢复优先使用本分支的在线读出及其 Adam 状态。
- 若中断，恢复时将本组未提交的日志段移至本地 uncommitted 记录。使用 16 次更新为一批的完整存档，255K 等批内节点的轻量权重精确对应更新号，不能用来续训。各组 300K 的 `final.pt` 指向该节点的轻量权重。完整状态保存在同目录 `resume.pt`。上次评估已完成时不会重复仿真。
- 只读汇总已有数据用 `./run.sh driving.py --partial` 和 `./run.sh telemetry.py --partial`。全部结束后依次执行 `./run.sh driving.py`、`./run.sh report.py`，仅重算统计和报告。单独补缺的评估入口示例为 `./run.sh evaluate.py --group D --step 300000`，复用已有完整输出。
- 设定见 `configs/experiment.json`。训练和评估的地图、权重、原始结局与运行字段均保存在各组独立目录。功耗及其他用户进程不在统计范围内。单张 GPU 的进程用时包含等待与调度，不能作专用设备性能保证。
