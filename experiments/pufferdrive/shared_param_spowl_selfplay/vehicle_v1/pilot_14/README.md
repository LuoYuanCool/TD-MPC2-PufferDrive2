# Pilot14-P0 复现实验

2026-12-20，服务器 `shared_param_spowl_selfplay/vehicle_v1/pilot_14`，本地 `work/pilot14`。先读 [源码和公式](AUDIT.md)。本目录是诊断副本，脚本不调用正式训练入口。服务器上保留原始指标、逐步 FP32 位移、Actor 快照、校正双头与随机数磁带。本地保留脚本、依赖审计快照、随机数磁带、逐场结果及全部统计，未重复下载数 GB 的参数位移。

## 运行顺序

在服务器原 `vehicle_v1` 下新建一个空的同级诊断目录，复制本目录的顶层 .py 和 .sh 文件，保留原有父目录布局。为防止追加 CSV 污染统计，复现应从空的 out 目录开始。使用原项目虚拟环境与 CUDA，严格 FP32。下面是串行等价命令，实际批处理按模型、重复和动作图块分进程，互不写入对方文件。不要在另一个位置单独复制部分依赖运行。原生环境导入会切换工作目录，写入路径以脚本绝对位置为准。

```bash
chmod +x run.sh
./run.sh verify.py
for m in D300 C300; do
  ./run.sh evaluate.py "$m" --groups A --smoke
  ./run.sh update.py "$m" smoke
  ./run.sh evaluate.py "$m" --groups A
  ./run.sh update.py "$m" grad
done
for m in D300 C300; do
  ./run.sh update.py "$m" update
  ./run.sh evaluate.py "$m" --groups B C1 C2 D E M
done
for m in D300 C275 C300; do ./run.sh actions.py "$m" 0 768 8; done
for m in D300 C300; do
  ./run.sh calibrate.py "$m"
  ./run.sh update.py "$m" F
  ./run.sh evaluate.py "$m" --groups F
  ./run.sh equal.py "$m"
  ./run.sh evaluate.py "$m" --groups BR C1R C2R DR ER MR FR
  ./run.sh evaluate.py "$m" --holdout --steps 32
done
```

每个动作文件包含连续 48 张开发图。每个存活状态的 13 行为一个原始分支和两种长度各 6 个候选。首次试跑 D300 前 48 张同时满足全量协议，正式汇总仅使用一次。所有模型的开发基准均对照原始逐场文件。服务器保留测试日志，正式脚本只读取模型目录直属的指标和 dev、holdout 直属的 CSV，不将测试数据带入统计。

在本地本目录用带 NumPy 和 pandas 的 Python，按下列顺序汇总。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B grad_stats.py
python -B action_stats.py out
foreach ($m in 'D300','C300') {
    python -B paired.py $m
    python -B paired.py $m --equal
    python -B paired.py $m --holdout
}
```

## 数据与解释

- D300、C275、C300 对应 Pilot12-D 300K、Pilot13-C 275K、Pilot13-C 300K。所有结果以模型分别报告。A 为冻结基线，B 为全更新，C1 截断 Q 本身，C2 截断含存活的整尾，D 截断所有过程项，E 仅截断到达尾头，M 当前梯度显式置零，F 独立校正后全更新。R 后缀表示同一次重复同节点，各臂从起点缩至最短终点位移，不增加学习率。以最小半径为共同尺度可避免外推，缩放后另核验方向及半径。
- `snapshot.json` 记录普通权重、恢复字段与检查点比对。`config.json` 记录固定 PID、尺度和 Adam 等。`stream0.npz` 复用原回放抽样和想象 RNG，后 3 条分别用 1400301、1400302、1400303 作为独立回放和想象种子。保存绝对窗口索引与各次完整前向的 CUDA RNG 状态。每条流预取两轮各 16 批，不在更新之间插入采集。
- `components.csv` 与 `pairs.csv` 是 14.2 原始表，all/pre/post 使用相同分母。q 是整尾，qonly 是分离出的头路径，survival 是二者之差。proj_total 为分量与总梯度点积除以总梯度模平方。cos_adam/dot_adam 对应每批单独从原始快照走一步。`grad_*.csv` 为跨批汇总，零向量角度留空。
- `update_重复_组.csv` 每行对应一笔真实更新。angle_B 比较同序号实际步，angle_task 比较当前组本位置上的原始任务梯度，angle_grad 比较施加的当前梯度，angle_mom 比较历史矩单独衰减的方向。300K 时偏差修正因子在 FP32 下已为 1。M 的 angle_grad 无定义。action、sat 在有效回放状态上按确定性均值动作计算。score/newscore 在相同批、相同噪声、原始未删减目标和原始双头上评分。forward 是用于更新的前向，F 允许不同。initial 是本次查询在初始参数的分值。`adam_summary.csv` 中 step32 是第 32 步本身，radius 才是累计位移模长。`equal.csv` 为终点缩放与方向核验。
- `dev` 和 `holdout` 内依次以重复、组、节点命名。0/1/2/3 为安全到达、首碰撞、首驶出、无事故超时。`*_scores.csv` 和 `*_pairs.csv` 为逐重复和配对均值，nXY 表示参照结局 X 转入新结局 Y。净变化单位为每次重复的场次，delta_pp 和 accident_pp 为百分点。共同到达时长差为新减旧。地图内保留全部重复，先按图取均值再成对重采样 20,000 次，种子 20261119。分组内按各组地图重采样。区间是逐对照的百分位区间，未作多重检验修正。
- F 沿用 head14 的 1024_0，排除开发和评估场景，训练侧已开图、前三步未结束的单主车结局，确定性自博弈。每个模型固定一次校正，16 批各 64，仅拟合任务和独立风险头。另取未开图 512 张验证，留出闭环复核取共同未开且排除这些集合的 256 张图。不同集合的车辆和交通模式以文件为准。
- `act_*.csv` 中 t 从 0 开始，h 为扰动步数。a、nom、d 带数字和 a/s 后缀分别为实际动作、名义和执行增量，a/s 表示纵向与转向。end 为首次正式结局所在的已执行步数，full 为原生终点，dist 为正式终点目标距离。R0 为真实当步过程奖励，R、Rcut 为完整与含首事故截断的过程回报，R3 为从第 4 个动作重新折现的尾回报。Q3real、Q3wm 使用同一实际动作前缀和第 4 个动作。q3 为模型自身反馈的想象尾 Q。taskacc 从互斥头的补集得到，risk 为独立安全读数。g_ 为外加动作增量的梯度。
- `action_pairs.csv` 为候选减原动作，sy/ay/ty 为成功、事故、超时之差，s_ 为基准梯度对实际施加增量的内积。`action_stats.csv` 的 count、hit_maps 是二元事件发生次数及涉及图数，n、maps 是分母与涉及图数。rank 只以实改且真实目标变化的配对为分母，预测平局不给正确分，另有 predtie、truetie。q0 要求首动作变化。net_safe_all 保留完全饱和的零干预。按每模型 768 张图整体成簇重采样 3,000 次，种子 1401，比例每次重算，分母为零的抽样跳过，少于两张相关图不估区间。多时刻和多动作等权，估计量是每对动作的均值，不能当作独立地图的成功率。
