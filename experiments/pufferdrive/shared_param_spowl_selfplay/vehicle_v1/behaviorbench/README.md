# Pilot29 接入 Behavior Benchmark

实验在 SSH 服务器的 vehicle_v1/behaviorbench 目录中运行。storage 是指向数据盘 /mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/behaviorbench 的软链接。原项目训练逻辑、检查点和上游受版本控制的文件保持原样。

## 查看结果

在服务器执行以下命令。

    cd ~/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/behaviorbench
    ./status.sh
    cat storage/results/official/pilot29/REPORT.md

完成后从 storage/results/official/pilot29 查看结果。

| 文件 | 内容 |
|---|---|
| REPORT.md 和 scores.png | 两组各八项分数、论文对照和分数损失来源 |
| summary.csv | 每个周车模型 1,000 场的得分、到达率、碰撞率、主责碰撞率、驶离道路率和通过条件后的分项均值 |
| episodes.csv | 完整 16,000 行，含原图、场景 ID、主车 ID、交互分数、终止状态和公式 1 分数 |
| summary.json | 模型来源、代码版本、清单校验值、数据重叠和未舍入指标 |
| pufferinter 和 pufferrandom | 分区 JSONL 原始日志、碰撞记录和每个周车的运行配置 |
| audit.json | 基于原始日志和逐回合 CSV 的十进制独立复算，附输入输出文件校验值 |
| parity.json | 用无缓存流程重跑每组头两项的全部 8 类周车，排除计时字段后逐项比较 |

storage/logs/official.log、prepare_v2.log、batch.log、parity.log 分别记录流程、地图核验、闭环评测和复核。storage/results/smoke 只用于调试接口，没有参与正式评分。

## 选模依据

select_model.py 读取 pilot_33_compare 的历史表和面板以及各实验的全车评测记录，按相同的地图、车辆、是否为 SDC 对齐。selection.csv 只包含可在同一套 768 张开发地图、4,861 辆有效车上比较的 200 个检查点。以全车安全到达数为主指标，Pilot29 在 130,000 步时为 4,517/4,861，Pilot31D 在 155,000 步时为 4,507/4,861。只报告单辆 SDC 的历史记录没有混入该排序。正式 Benchmark 不用于筛选检查点。

原权重为 ../pilot_29/job/snap/130000.pt。导出过程使用项目自身的 net29.get_actor 和状态摘要校验，得到 pilot29_130k.ts。export_check.json 和 adapter_check.json 记录原始权重、导出权重、1,104 条原环境观测和单样本动作一致性。已完成评测时保留现有导出文件，重复导出可能改变归档文件哈希。

## 项目架构和接入方式

训练阶段保留 TD-MPC2 的编码器、潜空间动力学和价值学习。Pilot29 在状态旁保留自车目标相对位置、速度和车长四个物理量，在策略与动力学网络首层注入运动信息。借助三步可微展开训练 Actor，并用真实闭环采集的策略反应和配对样本约束误差。部署沿用项目的确定性 Actor，不调用训练器、教师或 MPPI。原工程与上游模拟器的本地扩展在不同进程加载。

pilot29_planner.py 实现上游 BasePlanner。只读取当前观测、步号和开局的参考速度。保持主车 7 个量并补车辆类型，31 个邻车各去掉新增的类型字段，保留 128 个道路片段。最后补齐项目默认偏好 (1,1,1)、剩余时间比例和初始速度基准。1,151 维普通观测或带 10 个奖励特征的 1,161 维观测均映射为 1,126 维。周车偏好不输入主车策略。新环境按距离选取最多 31 个邻车，旧环境按遍历顺序截断。输出为 tanh 后的两个连续动作，由官方 classic 动力学解释。

## 数据和评测协议

- Waymo Open Motion Dataset 1.3.1 只下载 uncompressed/scenario/validation 下的 150 个分片。inventory_gcs.py 从 Google Storage 读取对象版本和校验值，ranges.py 直接向 Google Storage 发起带版本的 HTTPS 分段读取，禁用环境代理。首次下载的前段从 gcloud 临时文件中复用了已有内容，finish_first.py 负责校验后发布，后续复现无需这个辅助程序。
- Google Cloud CLI 的独立登录配置位于服务器个人目录，凭据不在项目中。登录和必要的令牌刷新可用服务器本地的认证代理，数据传输走服务器公网直连。请勿复制授权信息或将数据上传到公共仓库。
- prepare.py 校验每条 TFRecord 的长度和校验值，按 ScenarioMax 的多层道路过滤规则和导出文件名排序确定原始编号。只将清单所需的 1,781 张原图写成二进制，车道前后继来自同一个原始场景。上游程序重新计算每条清单所指定车辆的交互分数。核验通过后才写入 storage/official/verified.json 和分组的 provenance.json。官方清单完整保留，使用软链接避免一张图多份拷贝。
- 代码版本为 boschresearch/behavior-bench 的 549e8befbf17d382b2ff73a4d7728e8da1d05174 和 valeoai/ScenarioMax 的 fcc3579970d31ee72f7db503cc9dfa5e7ab49cb3。上游原权重来自 upstream/weights。mesh.py 加速数据转换，mesh_equivalence.json 记录与原版一致的样本。设置 BB_MESH=0 可在新建地图时使用原版。
- evaluate.py 调用上游 Evaluator 的逐图流程，逐次核对主车索引。使用 classic、连续动作、0.1 秒、目标半径 2 米、91 帧至多 90 步，评测随机种子为 42，CPU 单线程 FP32。周车包括 IDM、PPO、SMART、Expert 回放及四组条件策略。views.py 和 state_view.c 缓存只读状态并复用周车模型，每次重置状态。cache_equivalence.json 对照了 24 个测试回合。独立的复核任务对真实清单中的 32 个回合进行无缓存对照。
- aggregate.py 检查组别、主车、配置、权重哈希、行数、唯一性和地图校验值。每条记录按论文公式 1 独立重算。到达且没有主责碰撞和驶离道路时，得分为 20 × 舒适度 + 50 × 方向对齐 + 30 × 居中，否则记零。所有回合参与平均。JSONL 中 eq1_x100 是论文分数，score 是模拟器的原始日志字段。八项等权均值和总均值是本报告额外给出的比较指标。
- 论文表 1 的 PPO 和 PDM+PPO 数值为三个训练种子的均值。报告使用一个冻结检查点，对论文只做描述性比较。

## 在同一台服务器复核

已有完整数据时，无需下载。启动脚本使用文件锁并复用已完成且配置一致的记录，缺失或不符合清单的项目会阻止汇总。复用同一目录时保持分片大小 100。

    cd ~/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/behaviorbench
    ./bb.sh "$PWD/select_model.py"
    ./bb.sh "$PWD/test_adapter.py"
    nice -n 8 ./run_official.sh

仅在需要补齐数据时单独运行 ./download.sh。若要单独复核得分或重建报告，可以执行以下命令。

    ~/tdmpc2/.venv/bin/python -B aggregate.py official
    ~/tdmpc2/.venv/bin/python -B report.py
    ~/tdmpc2/.venv/bin/python -B audit_results.py

## 参考资料

- [Behavior Benchmark 论文 v2](https://arxiv.org/pdf/2605.10034v2)
- [官方数据与清单复现说明](https://github.com/boschresearch/behavior-bench/blob/main-behavior-bench/BENCHMARK.md)
- [Waymo Open Motion Dataset](https://waymo.com/open/data/motion/)
- [ScenarioMax](https://github.com/valeoai/ScenarioMax)
