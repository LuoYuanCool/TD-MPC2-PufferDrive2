# Pilot34 单线实测

> **2026-12-30 已按用户指令在 48,722 步保存停止。** 保留 job/STOP。下文命令为历史记录。请参阅 [停训实测报告](REPORT.md)。

正式 run 为 P34-20261230-seed1。只在服务器工程 pilot_34 内运行。重型数据由 job 指向 /mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/pilot_34。所有路径相对工程目录。程序只允许读取本轮模型和本轮回放。comparison 在独立分析进程中只读历史成绩。

## 已执行命令

```bash
python3 -B clock34.py >job/proof/clock.json
CUDA_VISIBLE_DEVICES='' bash cmd34.sh pilot34_core.py
CUDA_VISIBLE_DEVICES='' bash cmd34.sh isolate34.py
CUDA_VISIBLE_DEVICES=0 bash cmd34.sh warm34.py scratch P34-20261230-seed1
CUDA_VISIBLE_DEVICES='' bash cmd34.sh packet34.py 0
CUDA_VISIBLE_DEVICES=0 bash cmd34.sh iface34.py
nohup bash run34.sh </dev/null >>job/logs/runner.log 2>&1 &
nohup bash queue34.sh </dev/null >>job/logs/queue.log 2>&1 &
nohup python3 -B watch34.py </dev/null >>job/logs/watch.log 2>&1 &
```

零点及首包都已生成，禁止重跑上述初始化命令。预采完成前已冻结 C0，预采和 CPU 首包采集重叠，预采后核对指纹完全一致。选择 GPU 0。训练器读取 job/gpu。首次提交从 zero.pt 恢复自己的预采、随机流、主模型和拟合好的在线读出。优化器计数仅指世界模型及 Actor。

## 查看与恢复

```bash
python3 -B pulse34.py
python3 -B clock34.py --check job/logs/committed.csv
bash resume34.sh
```

resume34.sh 仅在本轮已有最近合法断点时启动恢复，不会越过 STOP。检查 job/ck/latest.json 及其中 anchor 字段指向的整包回放。每次故障先对照 job/logs/train.log 和 job/logs/exit.log。用户停止使用本轮 job/STOP。手工 STOP 后不自动重启。进度和性能见 job/train.json、job/eval.json、job/logs/watch.log。恢复时原子提交偏移外的日志尾部备份到 job/archive。先按版本和签名读取本轮已完成的包、纵向决策，已发布快照有同名异哈希时禁止覆盖。

## 单独复核

```bash
CUDA_VISIBLE_DEVICES='' bash cmd34.sh history34.py
CUDA_VISIBLE_DEVICES='' bash cmd34.sh geometry34.py
CUDA_VISIBLE_DEVICES='' bash cmd34.sh audit34.py
CUDA_VISIBLE_DEVICES='' bash cmd34.sh score34.py
python3 -B clock34.py --check job/logs/committed.csv --final
```

最后一行只在正式 350k 完成后执行。逐车评测见 job/eval_all。训练轨迹键、真实终局、逐车改动与掩码见 job/packet/{k}.audit、.actions、.refs、.pt。每步输入索引见 job/logs/samples.jsonl。K.f32 以步号顺序连续存储 [2,517,2] float32，依次为局部解前和写入后。随后校准事务见 job/gates/{s}.json、.result。每千步真实去项记录见 job/proof/probe_{s}.json。每步效果和反传量见 job/logs/steps.jsonl。

## 实现细节

独立梯度尺度取指数滑动二阶矩的平方根，衰减 0.99，分母加 1e-8，低于 1e-8 不放大。E 的新行为、反馈、配对分别取原梯度 RMS 的 3% 做比例系数，F 的响应、纵向水平、场景、配对分别取 10%、2%、2%、10%。主随机方向与新增确定性方向权重按执行包，留出正负多数超过 75% 时分别平滑。没有净成功翻转的样本只参与计数回归。K 为持久缓冲区，EMA 从 330000 起对参数和 K 一起按 2000 步半衰期记录。每八步更换的是样本组。每一步都执行两条反传、一次主 Adam、一次 Actor Adam、联合求解和同输入偏移测量。首包无响应正例时用真锚补位。候选首步和每千步必判，其余包内第一次越界触发一次。凡参与训练的数据都与比较程序分开。

统计中大偏角指绝对值至少 20 度，长距离至少 80 米，低速指初速绝对值低于 2 m/s。开局交互风险描述组采用两辆车匀速外推 3 秒内接近至 5 米以内，取 probe.h 中初始位置及速度。组间可重叠。原生预采和采集含 dev 与 confirm，辅助池排除了两者。地图配对自助法抽样 5000 次，区间不反映重复训练的不确定性。缺测不插值。投影去项和校准比较都不等于重新训练的因果效应。
