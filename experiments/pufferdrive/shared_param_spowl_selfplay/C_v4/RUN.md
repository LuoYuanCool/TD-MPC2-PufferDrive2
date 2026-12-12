# C_v4 运行与恢复

在本目录执行以下命令。使用训练机的 TD-MPC2 虚拟环境，需先安装现有原生环境并配置训练和验证 WOMD 地图。

```bash
systemd-run --user --unit=spowl-cv4 --collect --property=KillMode=mixed --property=TimeoutStopSec=15min --property="WorkingDirectory=$PWD" --property="StandardOutput=append:$PWD/logs/run.log" --property="StandardError=append:$PWD/logs/run.log" /bin/bash "$PWD/run.sh"
```

原生仿真从当前目录访问 `resources/`。本机此项是指向已安装 PufferDrive 的 `pufferlib/resources` 的符号链接；在新的检出目录中将该路径链接到本机已安装的同一版本资源目录。

通过 `systemctl --user status spowl-cv4` 查看调度状态。通过 `tail logs/run.log` 查看当前环节、更新数与实测速度。正式日志在 `logs/training.jsonl`，固定场景评估在 `evaluations/<更新数>/`。

需要暂停时向当前 **train.py 训练子进程** 发送 SIGTERM 并等待日志出现 `Paused with full state`。只保存可用 SIGUSR1。恢复时使用同一启动命令；脚本从最近成功写入的 `checkpoints/resume.pt` 继续。初始模型和各里程碑存为轻量权重，滚动完整断点使用同目录临时文件写完后原子替换。磁盘需为一份额外的在写断点预留空间。启动命令使用进程锁避免重复实例。
