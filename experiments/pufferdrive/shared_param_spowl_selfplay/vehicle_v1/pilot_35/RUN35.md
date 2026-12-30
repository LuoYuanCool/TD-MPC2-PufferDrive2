# Pilot35 单一训练链运行记录

- 训练机工程为 `/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/pilot_35`。
- 数据根为 `/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/pilot_35`，工程下 `job` 指向该目录。启动记录为 `job/logs/runner.log`，首个训练进程 134511，物理 GPU 1。当前 PID 和实际步数以实时检查、日志和断点为准。
- 运行标识为 `P35-20261230-seed1`。训练进程限定在本轮目录内读取模型。只保留本轮 raw E 和 H 作为评测模型。原生模拟环境、策略强化学习及读出依赖同机上级工程和 `/home/liangshuang/tdmpc2/.venv`。
- 冻结参考协议保存在本地同级最终执行版。启动源码哈希见 `job/proof/source-*.sha256`。独立 CPU 算子测试与历史成绩复算不进入学习进程。
- 本轮随机预采已完成 10,000 环境步，两个主优化器状态为空。零步指纹、样本包、首次提交、首批读回分列在 `job/proof`。此后不得再次预热或重新随机初始化。
- 训练执行顺序为 `setup35.py`、`warm35.py`、`packet35.py 0`、`iface35.py`、`run35.sh`。启动器负责从已存在的零点或唯一最新指针进入 `train35.py`。独立的 `queue35.sh` 和 `watch35.py` 在后台运行。
- 写锁为 `job/run.lock` 和 `job/train.lock`。退出后修复故障才可用以下恢复入口。出现 `job/STOP` 时保留现场，禁止自动恢复。

## 在训练机工程目录检查进度和恢复

```bash
python3 -B pulse35.py
tail -3 job/logs/runner.log
tail -5 job/logs/train.log | cut -c1-160
cat job/ck/latest.json
# 仅供确认训练已退出且允许从最近正确点恢复时执行
test -s job/ck/latest.json && test ! -e job/STOP && test ! -e job/proof/final.json && flock -n job/run.lock true && flock -n job/train.lock true && { nohup bash run35.sh </dev/null >>job/logs/runner.log 2>&1 & }
# 仅补评。评测器自行核对已完成清单
test ! -e job/STOP && flock -n job/queue.lock true && { nohup bash queue35.sh </dev/null >>job/logs/queue.log 2>&1 & }
# 只读监控
test ! -e job/STOP && flock -n job/watch.lock true && { nohup python3 -B -u watch35.py </dev/null >>job/logs/watch.log 2>&1 & }
```

每个滚动状态及其 JSON 都有引用关系。若有 anchor 字段必须保留对应完整回放。不要删除 `ck`、`packet`、`snap`、`proof`、`logs` 或锁文件。仅在训练机进行加载和复算。进度文件可能比执行日志滞后最多一个报告周期，磁盘可恢复点以已校验的 `ck/latest.json` 为准。

## 复算

```bash
python3 -B clock35.py job/logs/committed.csv
CUDA_VISIBLE_DEVICES='' bash cmd35.sh history35.py
CUDA_VISIBLE_DEVICES='' bash cmd35.sh score35.py
```

每 1k 评测以 `job/eval_all/步数.csv` 和带 SHA-256 的对应 JSON 为准。历史接入仅用隔离的逐车结果，30–40k 与 60–80k 窗口均要求齐点。按地图配对重抽 5,000 次，净增加为新增成功减去原成功丢失，区间只反映固定训练链下的地图变异。固定地图与原生采集池重叠。辅助池为独立排除后的 5,428 图。未满 350k 或末点评测未完成时，不作最终达标判断。
