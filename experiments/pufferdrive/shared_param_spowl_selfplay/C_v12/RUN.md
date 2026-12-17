# C_v12 单卡运行与恢复

从训练机项目根目录进入 `experiments/pufferdrive/shared_param_spowl_selfplay/C_v12`。依赖本机项目的 `.venv`、原生 PufferDrive、WOMD 训练和验证地图，以及同一工作树的 C_v6 至 C_v11 实现。任务不读取历史网络、存档、Replay 或读出拟合结果。保留原目录中的 `resources`、`cv6_hooks.h`、`cv6_probe.h` 只读链接。动态库、编译器缓存与短测使用本目录的 `build/`。

## 正式队列

```bash
cd /home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/C_v12
tmux new-session -d -s cv12_seed123 -c "$PWD" ./launch.sh
tail -n 10 logs/pipeline.log
```

固定 GPU 0。队列锁和各组训练锁拒绝重复启动。正式训练前先运行独立短测，成功记录存在时自动跳过。依次执行 D1、R1、B1、A1、R2、B2、D2、B3、D3、R3。每条曲线独立热身 10,000 世界步，正式更新 300,000 次。每个采集批次 16 个世界步及 16 次更新。每组均在热身后更新 0、5K、10K 以及之后每 10K 评估。300K 再跑两套历史场景复评。没有 C 组。

队列已启动时无需另开单组。队列未运行且短测已完成时，单组入口如下。

```bash
CUDA_VISIBLE_DEVICES=0 ./run.sh train.py --group D1
```

已完成组直接跳过。单组可指定 `--until 100000` 停在向量批次边界。训练进程收到 SIGUSR1 后在下一完整边界存档，收到 SIGTERM 或 SIGINT 后安全保存退出。等待该组暂停日志后重新使用相同队列命令。无需手工拷贝父存档。暂停期间不要变更配置，程序只恢复本组、同 Seed、相同配置的完整断点。单组日志里超出断点的未提交尾段会单独归档。每次闭环评估使用独立进程。评估失败时恢复同一队列，已完成节点评估可直接复用。

## 文件

- 各组 `configs/resolved.json` 记录实际配置，`warmup.json` 记录本次热身和拟合，`calibration.json` 记录 100K 反馈初始化。
- `checkpoints/step-xxxxxxxx.pt` 是精确更新号的评估权重。5K 对应本批 16 次更新中的第 8 次，完整恢复边界为 5,008。滚动完整存档为 `resume.pt`，另保留 100K、200K、300K 的 `resume-xxxxxxxx.pt` 和最后的 `final.pt`。同一时刻的同一文件通过硬链接保留。
- 本机项目盘空间有限。各组 `checkpoints` 链接到数据盘 `/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/C_v12/<组>/checkpoints`，搬迁时需一并保存实际文件。
- `logs/milestones.jsonl` 按权重可用时刻统计时间、总车辆交互与首生提交。完整计时记录见 `logs/complete.json`。每 2K 训练与诊断见 `logs/training.jsonl`、`logs/m1.jsonl`。实际采样与车辆反馈见 `logs/samples.jsonl`、`logs/feedback.jsonl`。
- 固定集保存到各组 `evaluations/<更新号>/`，复评保存到根目录 `independent/<组>/300000/` 与 `fresh/<组>/300000/`。每个目录含逐车 CSV、指定车 CSV 与 JSON。早期节点的真实输入取自同 Seed、同更新号的 R；R 不训练额外读出。

## 汇总

队列在每次评估结束后调用 `./run.sh driving.py --partial` 刷新已完成曲线。完整队列结束后自动执行以下步骤，仅读本轮存档和原始记录，覆盖本轮可再生汇总文件。

```bash
./run.sh common_readout.py
./run.sh driving.py
./run.sh report.py
```

第一个步骤使用 GPU 冻结前向，后两步仅用 CPU。汇总入口会调用早期配对及梯度统计。主报告为 `REPORT_CV12.md`。统计以场景联合重采样 20,000 次，每次包含同一场景所有车辆、各组、各时点与各 Seed。跨 Seed 的训练差异另报。主要终点为九条 R/B/D 曲线在共同总车辆转移区间的无事故到达率归一化面积之差 D−R。

### B1 的恢复记录

B1 的 180K 评估和保存完成后，系统盘空间用尽。最后一条速度记录为 184,960 次更新，最后可读取的监督梯度记录为 185,315，随后写入监督诊断日志时失败。未提交尾段单独归档至 `B1/logs/*.uncommitted.*`。从最近一致的 180K 完整状态恢复，统计只计入生效的训练轨迹，重算的尾段不重复计数。日志、评估、各组生成配置、图表、缓存与报告均经本地链接访问同名数据盘目录。学习曲线文件指向 `analysis/learning_curve.csv`。读写数据盘的开销属于本次实测，B1 中途更换存储位置影响墙钟可比性。
