# Stage 7.1 Phase A 缓存核查

1. 第 0 步裁决为 **BLOCKED**，已触发任务书的硬停止门控。
2. Stage 7 缓存覆盖 48 个审计场景。K=1 的 548 条原候选及匹配的 Cost-to-go 标签可用，原规划快照的观测和潜状态缺失。
3. K=3 和 K=5 的候选键、回报及集成评分可用，真实和预测末端状态均未落盘。
4. 两份检查点可读取。常规四源轨迹的 latent 无法恢复原候选池的精确分叉状态。
5. A1、A2 和逐头诊断均依硬停止规则暂停，当前结果不足以作 A/B/C/D 的机制裁决。

## 前置缓存核查

| 必需字段 | 状态 | 证据 |
|---|---|---|
| K=1 规划快照 z0 或 obs0 | 缺失 | 四个候选 JSON 分片没有初始潜状态、原始观测或快照。cal_audit/det 另存了独立采集轨迹的 z，候选分叉的活动掩码不同，无法验证精确的候选起点对应关系。 |
| K=1 原候选动作及候选键 | 具备 | 548 条。prefix 首步动作、scenario_id、target_track_id、generator 和 candidate_index 已保存。 |
| K=1 真实 Cost-to-go 及删失字段 | 具备 | observed_value[1]、common_value[1] 和 timeout 已保存。生成逻辑为候选首步后由冻结确定性 Actor 接管，超时附原始 Target 尾值。 |
| K=3/5 原候选键与后续 Cost-to-go | 具备 | K=3 为 571 条、K=5 为 574 条。缓存有候选键、prefix_contribution、observed_value、common_value、timeout 和 has_terminal_endpoint。 |
| K=3/5 每条候选实际 z_H_real 或 obs_H_real | 缺失 | 分支内 end_x 与编码后的 z_h 只在内存中使用，写盘仅保存 real_endpoint 集成评分。常规 P0/P1 轨迹没有原审计候选池的逐候选端点。 |
| K=3/5 implicit 预测 z_H_pred | 缺失 | 写盘只有 endpoint 和 same_action_endpoint 等集成评分，输入的预测潜状态未保存。精确重算还需要原分叉起点。 |
| K=3/5 P0 预测 z_H_pred | 缺失 | 候选池缺少原分叉观测及逐候选预测末端状态，只有集成评分。 |
| K=3/5 P1 预测 z_H_pred | 缺失 | 候选池缺少原分叉观测、重构历史输入及逐候选预测末端状态，只有集成评分。 |
| 每条候选五个独立 Cost 输出 | 缺失 | scores 条目长度为 2，对应 Reward Q 和 Cost 的集成标量。缺少候选输入，无法重新前向恢复单头输出。 |
| 两份 Critic 权重 | 具备 | CPU 只读加载确认 pre 为 10,000,000 步；post 为第 2 轮、3,636 次更新。两份 Cost 输出层均为 5 × 101 × 512。 |

逐候选文件由 `stage7_audit.py` 写出。原生分支从快照执行前缀，再由冻结确定性 Actor 接管。真实分支字段可以保留超时删失判定，但 512 维真实末端与三种预测末端均未写入候选记录。模型输出字段的两个数分别是已解码的 Reward 与 Cost 集成标量。

同场景的 `cal_audit/det` 轨迹与审计分叉使用同一地图和种子规则，但常规采集从所有车道开始有效，候选审计预先屏蔽起点在目标半径内的场景。两套采集没有对真实起点张量做逐值绑定，也没有保存原候选的真实末端观测。Stage 6.1 的轨迹来自 256 个历史验证场景。

[候选构建与落盘代码](../stage7_audit.py#L105) · [前向评分字段](../stage7_audit.py#L80) · [缓存字段 JSON](step0_cache_inventory.json) · [缓存字段 CSV](step0_cache_inventory.csv)

**BLOCKED · 第 0 步停止**
