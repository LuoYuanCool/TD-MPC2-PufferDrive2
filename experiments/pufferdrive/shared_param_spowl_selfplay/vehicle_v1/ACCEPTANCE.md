# vehicle_v1 环境验收

**CPU 通过**。北京时间 2026-12-16T20:47:13+08:00。正式训练与 GPU 梯度检查另记在 [pilot_01](pilot_01/STATUS.md)。以下短测使用固定动作和测试夹具，不作为模型成绩。

## 入口和隔离

本机来源为 `/home/liangshuang/pufferdrive/PufferDrive/pufferlib/ocean/drive/drive.h`。保留原始 Drive、Entity 声明，实测为 376、248 字节。以当前安装源文件为输入，仅应用一次 v2 对应改动，复用 C_v6 帧内速度快照和 DDR-v4 Global。预扫、初始化、原生 reset、推进、自动 reset 和快照共用私有版本。保留原 Classic 动力学和 1126 维输入，未引入额外实体特征。

- 初始化与 reset 使用 `/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/build/native/binding.cpython-310-x86_64-linux-gnu.so`
- 预扫和推进使用 `/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/build/native/ddr_bridge_all.so`
- 存取状态使用 `/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/build/native/native_state.so`
- 旧进程独立加载 `/home/liangshuang/pufferdrive/PufferDrive/pufferlib/ocean/drive/binding.cpython-310-x86_64-linux-gnu.so`、`/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/C_v12/build/native/ddr_bridge_all.so` 和 `/home/liangshuang/pufferdrive/experiments/ppo_continuous_baseline/build/native_state.so`，原配置仍为 `control_agents`。旧库对照在相同的机动车控制选项下，两种顺序得到位置与速度 [[8.5, 0.0], [8.0, 0.0]]，旧缺陷可复现。

## 计数与名单

以 control_vehicles、create_all_valid、容量 32 和原始有效位判定入场，SDC 索引、类型及有效位均通过。按原资格确定受控车后，另一次遍历登记其余有日志的机动车、行人和骑行者，真实静态道路对象不参与控制。用 scenario_id 和 track_id 配对，旧受控机动车身份无增减。非机动车移出控制列表造成槽号变动。10,768 个场景互不重复，无临时换图。

|清单|地图|机动车|≥100 m|指定车|圈外指定车|全部圈外|槽号变化|背景初始未知|回场未知帧|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 10000 | 62151 | 10144 | 10000 | 8721 | 60872 | 7742 | 163945 | 50234 |
| fixed | 256 | 1462 | 271 | 256 | 224 | 1430 | 196 | 4541 | 1445 |
| independent | 256 | 1471 | 288 | 256 | 256 | 1471 | 235 | 3880 | 1265 |
| fresh | 256 | 1578 | 319 | 256 | 256 | 1578 | 115 | 3627 | 1305 |

[预扫明细](manifests/census.json)及 [固定集](manifests/fixed.csv)、[复评一](manifests/independent.csv)、[复评二](manifests/fresh.csv)、[训练集](manifests/train.csv)均已冻结。[旧版机动车成绩与事故分型](manifests/OLD_MOTOR.md)直接重算自原记录，缺少对方类型的正式记录保留未知。未补跑 M4。

## 速度与回场

本机 drive.py 对已有速度字段直接写盘，缺失时写零。不能由此证明初帧及回场帧的速度只使用了过去观测，两类均单独统计并置零。连续有效帧逐轴与相邻位置 / 0.1 s 比较，非有限、差异大于 0.001 m/s 或零速但位置有变化时回退后向差分。无跨缺帧插值。原始 Z 速度经常不匹配。全量预扫有 8 个水平速度异常帧，详见[位置跳变记录](manifests/velocity_xy_exceptions.csv)。部分连续有效坐标跳变很大，按规则保留差分，未裁速或替换轨迹。

- 受控 101、102 与背景 103 换序后，两组均从 8 m 到 8.5 m、5 m/s，跟车参考上限均为 6.666667 m/s。邻车第七维检查保留符号。未标 expert 的行人、骑行者可见且两者都能在首动作触发机动车碰撞。停车、低速、逆向、假零速回退均通过。
- 合成缺口 2–4 帧无观测、无碰撞、无跟车、三轴速度为零。第 5 帧回场且重叠，原生事故与独立重叠各计 1，第 6 帧 −4 m/s。主动移除和停用后未重新入场。第 90 帧自动重置后初始实体状态逐值一致。首次合成测试的道路上沿恰处 5 m 网格边界，关闭时出现分配错误。仅调整测试地图外侧道路位置并复测，未改真实地图或原网格逻辑。
- 真实地图 [2538, 8147, 3712, 7199, 7579] 经正式采集器与评估器对齐。28 辆机动车、1678 条真实首生转移，15898 次邻车速度检查，6676 个相邻有效帧，缺帧 1585 次，回场 16 次。身份、单车累计 DDR、事故、到达、终奖、首生和 Replay 成本标签一致。另在训练入口验证 16 槽更换 16 次、92 辆正式口径测试首生。测试 Replay 已隔离，不参与正式训练。

## reset、终奖与断点

- 原始生成桥会写入重置碰撞历史。已限定在新环境清除该写入，保留初始观测事故位和 Replay 占位行。重置碰撞后首动作干净到达，终奖 0.09375，任务类 0、PID 成本 0。首动作撞行人与到达同帧，终奖 0，任务类 90、PID 成本 1。两车 Replay 事件序列 [0, 0, 0, 1]。
- 真实地图 2538、轨迹 646 在第 19 帧缺口内写完整测试存档，重开同图并恢复。第 20 帧回场，比较至第 90 帧，身份、观测、速度、DDR、原生奖励、事故、PID 状态、队列、Replay 和下一批 256 窗口全部逐值一致，数值容差 0。Replay 从 44 行增至 1370 行，反馈 22 辆。
- D+ CPU 短测验证所有有效目标的监督权重和为 1，终止动作保留，不能越过时间断裂或无效行，未产生额外主干梯度，沿用原 Replay 采样及每次一次读出更新。正式公共起点仅用 C_v12 原熵及系数 0.0001，C_v13 已取消，队列无此依赖。

## 复跑

从 `/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1` 执行，原清单存在时逐项核对并复用。

```bash
./cpu.sh env.py
./cpu.sh manifest.py
./cpu.sh old_results.py
./cpu.sh pilot_01/pilot_test.py --cpu
./cpu.sh acceptance.py
cd pilot_01
./launch.sh
```
