# 第二轮复跑与数据索引

仅在 `vehicle_v1/pilot_02_mppi` 下运行，沿用现有训练机 Python 环境、第一轮存档与只读二进制库。共享 GPU 期间不调整其他任务。完整评估缓存按代码、权重、种子、分支、节点、策略和清单标识复用，身份不匹配停止。新代码版本须用独立输出位置。旧队列不参与。无权重的机器不能直接重建结果。

### 工程测试和冻结阶段

```bash
cd /home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/pilot_02_mppi
export CUDA_VISIBLE_DEVICES=0
test -f build/geometry02.so || ./geometry02.sh
./run.sh preflight02.py
./run.sh testeval02.py
./run.sh freeze02.py
./run.sh suite02.py frozen history
./run.sh intervention.py --check
./run.sh intervention.py
./run.sh restore02.py
CUDA_VISIBLE_DEVICES='' ./run.sh report02.py frozen
```

只想恢复未完成评估时使用 suite02.py 的对应阶段。首轮 300K 的 A 补首事故帧，B、D 的 280K 和 290K 补复评。干预只依赖 B 和 D 的固定集 A。旧档及 16 个在途环境只读导入，短测通过后使用 train_reports/restore.json，正常恢复不重复运行短测。正式续训前必须先有 frozen_report.md 和 budget.json。

### 训练和终点评估

```bash
./paired02.sh
./check02.sh
```

脚本按共同终点先 T0 后 T1、分别在每个 10K 验证 A。若中断，以同一命令读取自己的滚动断点并保留未提交的日志尾部。训练完整结束后每组的 logs/complete.json 防止重复更新。需要单独重建评估或报告时使用下列命令。

```bash
./run.sh suite02.py final
CUDA_VISIBLE_DEVICES='' ./run.sh train_summary.py
CUDA_VISIBLE_DEVICES='' ./run.sh report02.py final
CUDA_VISIBLE_DEVICES='' ./run.sh stats02plan.py
CUDA_VISIBLE_DEVICES='' ./run.sh stats02status.py
```

### 只读历史统计

```bash
export CUDA_VISIBLE_DEVICES=''
for module in history_replay history_dplus history_nodes history_frames history_boot history_timeline
do
  nice -n 12 ./run.sh "$module.py"
done
```

[工程核验](reports/engineering.md) · [历史](timeline.md) · [D+](dplus_check.md) · [真实干预](intervention.md) · [冻结评估](frozen_report.md) · [恢复与训练](train_report.md) · [终点对照](endpoint.md) · [完整评估索引](tables/evaluation_index.csv)。

逐格目录为 eval/分支/绝对更新数/场景集/模式_范围，含首生逐车 vehicles.csv、actions.npy、frames.npz、延迟 latency.csv、带指纹及摘要的 summary.json。规划格另含 planning.npz，可按 lane、slot、tick 和清单对应实际执行动作。train_configs/branches.json 绑定公共 D 源文件与权重。T0 和 T1 的 checkpoints 和 logs 各自独立。日志包含随机提案与执行值、Replay 全池及近期池抽样、完整监督、PID 与优化器状态。故障记录保留在 logs，已完成评估可重复校验但不覆盖。
