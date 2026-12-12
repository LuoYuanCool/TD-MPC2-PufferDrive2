# 原生逐车奖励与首生起点事故

当前训练与正式评估均调用 C_v5 本地桥接产物。桥接从 PufferDrive 的 drive.h 生成 drive_observed_all.h，逐车加入 DDR 观测钩子。

## 同一步内的速度读取

1. c_step 先推进回放车，然后完成所有受控车的 Classic 动作，把当步位移与世界坐标系速度 vx、vy 写入车辆。再按原生槽位顺序循环计算各车的事件、奖励和到达。
2. 对每辆车，先调用 measure_ddr_all，再处理该车到达。首生到达分支立即将该车 vx、vy 清零。此时车辆仍在原位置，respawn_timestep 仍为 −1。record_all_agents 在整轮奖励结束后采集原生速度，之后才对到达者执行 respawn_agent。
3. DDR 对自身到达步用 (post_xy – pre_xy)/dt 求速度，对其他有效车辆直接用 other->vx / vy 计算 TTC、投影前车速度。故后序槽位若把先到达者纳入交通计算，就读到零；先序槽位仍可读到后到达者的当步速度。相邻车是否纳入 TTC 或前车规则取决于车型、几何和其余有效性过滤。该顺序语义已确认。现有逐车 CSV 无同帧邻车身份与清零前速度，无法据此量化受影响车数、风险分偏差或对训练成绩的净影响。
4. set_start_position 将未受控车 vx、vy 置零；move_expert 随轨迹更新位置和航向，未同步更新 vx、vy。该语义与受控车首生到达当帧的清零是两种不同来源。

代码位置使用本次桥接真实编译输入。[原生循环](../build/native/build/drive_observed_all.h#L2087) · [本车 DDR 与清零顺序](../build/native/build/drive_observed_all.h#L2156) · [邻车原生速度读取](../build/native/pufferdrive_ddr_v1.h#L165) · [DDR 车辆列表](../build/native/ddr_hook_all.h#L26)。

## 初始化事故与已保存首生轨迹

本次查询只初始化正式评估使用的原生地图，保持分组、相同初始化 seed、目标车选择和原生观测，仿真步数为 0。原生重置时先 compute_agent_metrics，再 compute_observations。读首动作前的 collision_state（1 为碰撞，2 为出界），与同车原生 obs[5] 的事故位核对。按地图、原始场景 ID 和 track ID 一对一匹配已完成评估 CSV，并核对起点到目标的距离与目标车标记。

事故后干净到达 = 首动作前已有事故 且 首生到达 且 第 1 个实际动作至到达步的碰撞帧和出界帧均为 0。历史 safe_success 从第 1 个动作后计数；DDR 则会把 reset 时的事故写入 history.unsafe，使该首生到达的安全终点奖励不发放。初始距离≤2 m 的车辆即使没有事故，其奖励距离门也为零。逐车 CSV 保存各类事故帧总数，未保存首个动作步事故标签，无法从它单列第 1 步事故的总次数；下面的命中车辆均可确认该步零事故。

- fixed 的 256 张地图共 1802 辆首生车。reset 时碰撞 0 辆，出界 2 辆。
- independent 的 256 张地图共 1691 辆首生车。reset 时碰撞 0 辆，出界 1 辆。
- C_v4@200K 基准的 all_ppo 中，地图 6322 轨迹 4632、地图 8147 轨迹 2311 的首生均只有一个动作步；这一步到达且出界，因而能从已存帧数精确区分首动作后事件与 reset 事件。
- C_v4@200K 基准的 default_actor 中，地图 6322 轨迹 4632、地图 8147 轨迹 2311 的首生均只有一个动作步；这一步到达且出界，因而能从已存帧数精确区分首动作后事件与 reset 事件。

| 场景 | 模型 / 模式 | 更新步数 | 起点事故后干净到达（/全车数） | 其中起点碰撞 / 出界 | 已存无事故到达数 | 若计入起点事故的无事故到达数 |
|---|---|---:|---:|---:|---:|---:|
| fixed | A / default_actor | 150,000 | 0/1802 | 0 / 0 | 576 | 576 |
| fixed | A / default_actor | 200,000 | 0/1802 | 0 / 0 | 264 | 264 |
| fixed | A / default_actor | 250,000 | 0/1802 | 0 / 0 | 546 | 546 |
| fixed | A / default_actor | 300,000 | 0/1802 | 0 / 0 | 272 | 272 |
| fixed | B / default_actor | 150,000 | 0/1802 | 0 / 0 | 497 | 497 |
| fixed | B / default_actor | 200,000 | 0/1802 | 0 / 0 | 229 | 229 |
| fixed | B / default_actor | 250,000 | 0/1802 | 0 / 0 | 280 | 280 |
| fixed | B / default_actor | 300,000 | 0/1802 | 0 / 0 | 231 | 231 |
| fixed | C / default_actor | 50,000 | 0/1802 | 0 / 0 | 737 | 737 |
| fixed | C / default_actor | 100,000 | 0/1802 | 0 / 0 | 554 | 554 |
| fixed | C / default_actor | 150,000 | 0/1802 | 0 / 0 | 1045 | 1045 |
| fixed | C / default_actor | 200,000 | 0/1802 | 0 / 0 | 803 | 803 |
| fixed | C / default_actor | 250,000 | 0/1802 | 0 / 0 | 267 | 267 |
| fixed | C / default_actor | 300,000 | 0/1802 | 0 / 0 | 222 | 222 |
| fixed | C_v4 / default_actor | 0 | 0/1802 | 0 / 0 | 136 | 136 |
| fixed | C_v4 / default_actor | 10,000 | 0/1802 | 0 / 0 | 514 | 514 |
| fixed | C_v4 / default_actor | 50,000 | 0/1802 | 0 / 0 | 1065 | 1065 |
| fixed | C_v4 / default_actor | 100,000 | 0/1802 | 0 / 0 | 1194 | 1194 |
| fixed | C_v4 / default_actor | 200,000 | 0/1802 | 0 / 0 | 1191 | 1191 |
| fixed | C_v4 / default_actor | 500,000 | 0/1802 | 0 / 0 | 1179 | 1179 |
| fixed | C_v4 / default_actor | 1,000,000 | 0/1802 | 0 / 0 | 1106 | 1106 |
| fixed | C_v4 / default_actor | 2,000,000 | 0/1802 | 0 / 0 | 1124 | 1124 |
| fixed | C_v4 / default_actor | 3,000,000 | 0/1802 | 0 / 0 | 932 | 932 |
| fixed | baseline / all_ppo | 200,000 | 0/1802 | 0 / 0 | 1496 | 1496 |
| fixed | baseline / default_actor | 200,000 | 0/1802 | 0 / 0 | 1191 | 1191 |
| fixed | prefix / default_actor | 50,000 | 0/1802 | 0 / 0 | 654 | 654 |
| fixed | prefix / default_actor | 100,000 | 0/1802 | 0 / 0 | 709 | 709 |
| independent | C_v4 / all_ppo | 200,000 | 1/1691 | 0 / 1 | 1401 | 1400 |
| independent | C_v4 / default_actor | 200,000 | 1/1691 | 0 / 1 | 1105 | 1104 |
| independent | best / default_actor | 150,000 | 1/1691 | 0 / 1 | 949 | 948 |

prefix 是 A/B 共用的 50K、100K 结果。输出只纳入已经完成的评估。全量统计含每种策略的全部车辆、全部目标车、圈外目标车三个口径，保留模型和冻结 PPO 权重路径。

[所有评估节点与统计分母](../analysis/lifecycle/initial_incident_outcomes.csv) · [逐车命中列表](../analysis/lifecycle/initial_incident_then_safe_goal_vehicles.csv) · [全部初始事故车的首生结果](../analysis/lifecycle/initial_incident_vehicles_by_evaluation.csv) · [固定集原生初始状态](../analysis/lifecycle/reset_fixed.csv)。
