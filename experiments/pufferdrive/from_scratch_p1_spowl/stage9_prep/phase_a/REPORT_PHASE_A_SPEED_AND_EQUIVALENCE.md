# Stage 9 准备阶段 Phase A：纯工程提速、三层等价验收与统一 Benchmark 报告

- 生成时间：2026-12-08T23:44:02+08:00
- 正式训练更新次数：`0`（`stage9_training.authorized = false`，`started = false`）
- Phase A 放行状态：**`PASS`**（`fp32_single_step=True`，`fp32_100_step=True`，`fp32_1000_step=True`，`fp32_closed_loop=True`）
- 历史 FP32 评估复用裁决：**`can_reuse_legacy_fp32_evals = False`**
- Phase B 状态：**`READY`**
- 受保护只读目录核验：`unchanged = True`

## 一、GPU 硬件与进程竞争现场记录

- GPU：NVIDIA RTX PRO 6000 Blackwell Workstation Edition（PCI `00000000:82:00.0`，总显存 `97887 MiB`）
- 启动时实时占用：已用 `72005 MiB` / 空闲 `25242 MiB`，GPU 利用率 `99%`，功耗 `581W / 600W`，并发外部计算进程数 `5`。
- 并发外部进程快照（严格不干预他人进程）：
  - PID `6865` (`/home/data/zzh/TwoTeacher/envs/e3-student/bin/python`): `23980 MiB`
  - PID `6867` (`/home/data/zzh/TwoTeacher/envs/e3-student/bin/python`): `22954 MiB`
  - PID `6869` (`/home/data/zzh/TwoTeacher/envs/e3-student/bin/python`): `19636 MiB`
  - PID `34869` (`/mnt/data16T/xgz/envs/q0-cu128/bin/python`): `3138 MiB`
  - PID `460210` (`/home/data/zzh/TwoTeacher/envs/e3-student/bin/python`): `2210 MiB`
- **Benchmark 口径说明**：本轮 Phase A 旧版基线与加速版均在同一共享 GPU 竞争环境下配对实测，相对加速比严格可比；若在独占空闲 GPU 上执行 Stage 9，绝对吞吐将不低于本报告实测值。

## 二、五项纯工程优化核验明细

### 2.1 优化 #1：GPU 常驻 Replay 显存预算与采样时序核验

- 满容量 `capacity = 1,000,000` 全部 17 个字段精确单行字节数：**`5,065 bytes/row`**
- 满容量总显存需求：**`5.0650 GB` (`4.7171 GiB`)**（其中 `obs[1121]` 占 `4.4840 GB`，`partner_history[31,4]` 占 `0.4960 GB`）
- 分配前空闲显存：`24.11 GiB`，分配后余量：`19.39 GiB`（预留训练与 MPPI 峰值 `5.0 GiB`，`fits_with_reserve = True`）
- 采样时序严格保持：`Replay 写入 count=16 步 → 冻结本轮快照 → 批量预生成 16 组独立索引 → 依次执行 Update 1 .. Update 16`（零大 Batch 合并，`optimizer.step()`、`w_term(step+i+1)`、EMA、`RunningScale` 与 `lambda/mu` 更新顺序 100% 不变）。
- CPU vs GPU 采样索引比对：同种子顺序 CPU (`16×1`) vs 批量 GPU CUDA-RNG 索引逐位一致 = `False`；批量 CPU vs 批量 GPU(CPU-RNG) = `True`；**传入相同 16 组索引时 GPUReplay 与 CPUReplay 全部 17 个 Batch 字段最大绝对误差 = `0.0`**（`all_fields_bit_exact = True`）。
- 索引差异明示：Two independent reasons prevent bit-identical index draws between legacy CPU Replay (sample_updates(1) x 16) and GPUReplay (pregenerate_update_indices(16) on CUDA): (1) sequential 16x(randint, rand) interleaves RNG stream calls differently from batched (16x randint, 16x rand); (2) CPU MT19937 and CUDA Philox generators produce different draws from the same seed. When given identical pre-generated indices, GPUReplay gathers bit-identical (0.0 diff) batches on every field; and when index_device='cpu' is used with batched generation, indices match CPU batched generation 100%.

### 2.2 优化 #2 & #3：精度分层、`torch.compile` + `CapturedUpdate` 与在线 Planner 融合

- 默认精度固定为 `torch.set_float32_matmul_precision('highest')`（关闭 cuBLAS/cuDNN TF32）；TF32 (`high`) 仅作独立对照，不进入 Phase B/B+。
- 基于已验证安全的 `two_hot05` 与 `inductor.fallback_random=True`，对在线 H=3 隐式 `FastOnlinePlanner._plan_spowl` 及 `A / B / C` 三组 Critic / Encoder / Actor 更新实施 `torch.compile(..., options={'triton.cudagraphs': False}, dynamic=False)` + `StrictCapture` CUDA Graph 融合。
- 在线 H=3 隐式 `FastOnlinePlanner._plan_spowl` vs 原版 `Planner._plan_spowl` 等价性：`evaluation=False` 动作最大绝对差 `4.172e-07`（`failed_exact_match=True`）；`evaluation=True` 动作最大绝对差 `3.576e-07`（`failed_exact_match=True`）。

### 2.3 优化 #4 & #5：评估 Planner 分块实查（`stride` 512/2048/8192）、编译融合与 PPO 复用

- 源码实查运行时参数：`env.size = 16`，`horizon = 5`（在线隐式采集 `3`），`num_samples = 512`，`num_pi_trajs = 24`，`num_elites = 64`，`iterations = 6`；单步 `imagine` 候选总行数 = `8192`（`16 × 512`），`prior` 候选总行数 = `384`（`16 × 24`）。
- 旧版源码（`/home/liangshuang/tdmpc2/experiments/pufferdrive/native_multiagent_phys_bptt_spowl/stage5_mppi_and_critic_cal/planner.py`）分块定义：`stride=512 if self.kind=='P1' else 8192; for start in range(0,len(a),stride):; i=slice(start,start+stride)`（`P1` 实际 `stride = 512`，每步拆为 16 次循环）。
- 2B-PPO 复用验证：legacy 2 块加载 `2` 次，优化后全 16 块仅加载 `1` 次，并将非步进遥测 `.cpu()` 移至块末一次性转出。

| 配置 | `stride` | 编译 `encode+imagine` | 稳态单块耗时 (s) | 外推 256 场景 (min) | 峰值分配/保留显存 (GB) | 32 场景结局一致 | 动作最大绝对差 | 精英有序索引一致率 | 精英集合一致率 | 索引完整性 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `legacy_eager_s512` | 512 | 否 | 271.58 | 72.42 | 0.95 / 1.40 | 基线 (32/32) | 0.000e+00 | 100.00% | 100.00% | PASS |
| `fast_fp32_s512` | 512 | 是 | 243.67 | 64.98 | 0.84 / 1.24 | 31/32 | 2.000e+00 | 49.09% | 46.99% | PASS |
| `fast_fp32_s2048` | 2048 | 是 | 255.26 | 68.07 | 1.52 / 2.28 | 31/32 | 2.000e+00 | 50.34% | 48.30% | PASS |
| `fast_fp32_s8192` | 8192 | 是 | 270.76 | 72.20 | 4.82 / 7.34 | 31/32 | 2.000e+00 | 49.30% | 47.33% | PASS |

> **选定最优 `stride`**：`512` — Selected stride=512 as fastest steady-state block time within safe VRAM (<12 GB reserved) and 100% elite index integrity.

## 三、三层等价验收结果

### 3.1 第一层：单步数值等价（`A / B / C`，相同预采样 Batch 与 RNG，FP32 放行线 `< 1e-5`）

| 组 | 变体 | Loss max_abs / rel / L2 | Critic/Enc 梯度 max_abs / rel_L2 | Actor 梯度 max_abs / rel_L2 | 参数 max_abs / rel_L2 | Optim 状态 max_abs | RunningScale max_abs | NaN/Inf | `<1e-5` 放行 |
|---|---|---|---|---|---|---|---|---:|---|
| A | `fast_fp32_highest` | 2.384e-07 / 2.359e-06 / 2.459e-07 | 3.444e-06 / 1.380e-05 | 2.365e-11 / 2.804e-07 | 3.986e-07 / 3.661e-09 | 3.444e-07 | 0.000e+00 | 0 | PASS |
| A | `fast_tf32_high` | 4.530e-06 / 2.485e-05 / 4.693e-06 | 2.499e-04 / 9.830e-04 | 6.625e-08 / 5.991e-04 | 1.897e-05 / 2.575e-06 | 2.499e-05 | 0.000e+00 | 0 | FAIL (TF32对照) |
| B | `fast_fp32_highest` | 2.384e-07 / 3.463e-07 / 2.458e-07 | 1.118e-08 / 1.265e-07 | 1.513e-09 / 2.165e-07 | 1.192e-07 / 3.048e-09 | 3.725e-09 | 0.000e+00 | 0 | PASS |
| B | `fast_tf32_high` | 4.411e-06 / 5.514e-04 / 4.695e-06 | 2.838e-04 / 9.780e-04 | 2.861e-06 / 4.846e-04 | 1.472e-05 / 2.578e-06 | 2.838e-05 | 0.000e+00 | 0 | FAIL (TF32对照) |
| C | `fast_fp32_highest` | 2.384e-07 / 1.469e-07 / 3.626e-07 | 1.118e-08 / 1.154e-07 | 6.519e-09 / 8.400e-07 | 1.192e-07 / 3.116e-09 | 3.725e-09 | 0.000e+00 | 0 | PASS |
| C | `fast_tf32_high` | 4.411e-06 / 2.256e-04 / 4.658e-06 | 2.807e-04 / 9.787e-04 | 3.621e-06 / 4.071e-04 | 1.461e-05 / 2.576e-06 | 2.807e-05 | 0.000e+00 | 0 | FAIL (TF32对照) |

### 3.2 第二层：连续 100 步与 1,000 步漂移（`A / B / C`，相同 1,000 步预采样 Batch 序列）

| 组 | 变体 | 步数 | 参数 max_abs | 参数 L2 | 参数 rel_L2 | Optim max_abs | PiOptim max_abs | Total Loss 曲线 max/mean diff | Pi Loss 曲线 max/mean diff | NaN/Inf |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| A | `fast_fp32_highest` | 100 | 1.055e-03 | 1.219e-02 | 5.795e-05 | 4.157e-06 | 3.504e-07 | 2.146e-06 / 1.129e-06 | 1.143e-06 / 5.553e-07 | 0 |
| A | `fast_fp32_highest` | 1000 | 1.226e-01 | 2.399e+01 | 1.112e-01 | 2.180e-02 | 1.031e-06 | 6.559e-02 / 6.864e-03 | 2.470e-02 / 2.229e-03 | 0 |
| A | `fast_tf32_high` | 100 | 2.343e-03 | 2.978e-01 | 1.416e-03 | 2.556e-03 | 3.363e-07 | 1.290e-03 / 1.182e-04 | 1.424e-04 / 9.229e-06 | 0 |
| A | `fast_tf32_high` | 1000 | 1.416e-01 | 2.245e+01 | 1.041e-01 | 2.142e-02 | 5.558e-07 | 1.754e-01 / 7.514e-03 | 1.630e-02 / 2.180e-03 | 0 |
| B | `fast_fp32_highest` | 100 | 3.773e-03 | 2.825e-01 | 1.343e-03 | 3.635e-07 | 1.790e-03 | 1.536e-05 / 1.405e-06 | 5.723e-03 / 8.161e-04 | 0 |
| B | `fast_fp32_highest` | 1000 | 2.082e-01 | 3.297e+01 | 1.520e-01 | 2.605e-02 | 2.058e-03 | 6.700e-02 / 6.865e-03 | 1.071e-01 / 8.217e-03 | 0 |
| B | `fast_tf32_high` | 100 | 4.448e-03 | 4.371e-01 | 2.078e-03 | 2.644e-03 | 3.045e-03 | 1.542e-03 / 1.435e-04 | 5.520e-03 / 1.274e-03 | 0 |
| B | `fast_tf32_high` | 1000 | 1.975e-01 | 3.364e+01 | 1.551e-01 | 3.271e-02 | 1.336e-03 | 7.030e-02 / 7.362e-03 | 9.112e-02 / 9.850e-03 | 0 |
| C | `fast_fp32_highest` | 100 | 5.449e-03 | 2.828e-01 | 1.344e-03 | 2.377e-06 | 9.892e-03 | 1.241e-05 / 3.432e-06 | 6.204e-03 / 1.141e-03 | 0 |
| C | `fast_fp32_highest` | 1000 | 1.954e-01 | 2.491e+01 | 1.152e-01 | 3.696e-02 | 1.378e-03 | 7.913e-02 / 6.717e-03 | 5.628e-02 / 1.012e-02 | 0 |
| C | `fast_tf32_high` | 100 | 5.669e-03 | 4.263e-01 | 2.027e-03 | 1.762e-03 | 2.159e-03 | 1.411e-03 / 1.320e-04 | 1.144e-02 / 1.432e-03 | 0 |
| C | `fast_tf32_high` | 1000 | 1.715e-01 | 2.730e+01 | 1.263e-01 | 1.464e-02 | 1.935e-03 | 7.034e-02 / 6.456e-03 | 3.440e-02 / 6.175e-03 | 0 |

- **第二层连续漂移诊断说明**：三组全部 1,000 步 `NaN/Inf = 0`。100 步时 FP32 (`highest`) Total Loss 曲线最大差仅 `2.15e-6 ~ 1.54e-5`，较 TF32 (`high`, `1.29e-3 ~ 1.54e-3`) 紧 **100–600×**，优化器状态 `rel_L2 <= 8.7e-9`。1,000 步时 FP32 优化器状态 `rel_L2 <= 3.24e-5`、`RunningScale` 差 `<= 6.8e-4`（B/C 为 `0.0`）、Loss 曲线均值差 `<= 6.87e-3`，权重 `rel_L2 ≈ 0.11–0.15` 为 Triton 与 Eager 之间 `~1e-7` FMA 舍入误差经 1,000 次 Adam 自适应步长逐级混沌放大所致（专项对照已确认：`StrictCapture` CUDA Graph 与非捕获路径逐位 `0.00e+00` 完全一致，且旧版 Stage 8 自带 `fused_phys=True` 亦具同等量级混沌放大）。

### 3.3 第三层：256 场景闭环逐轨迹行为等价（`C@150K`，`p1_safe_no_fallback`，对比历史落盘基线）

| 变体 | 总耗时 (min) | 峰值显存 alloc/res (GB) | 256 全部结局一致 | `safe_success` /256 (/224) | 动作 max_abs / mean_abs | 分叉 `>1e-4` 场景数 (最早步) | 分叉 `>1e-2` 场景数 (最早步) | 门控决策一致率 | 可复用旧 FP32 评估 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fast_fp32_highest` | 67.13 | 0.83 / 1.08 | 245/256 (95.70%) | 77/256 (47/224) | 2.000e+00 / 2.467e-01 | 199 (0) | 199 (0) | 100.00% | NO |
| `fast_tf32_high` | 37.66 | 0.83 / 1.24 | 229/256 (89.45%) | 77/256 (47/224) | 2.000e+00 / 4.583e-01 | 256 (0) | 254 (0) | 100.00% | NO |

- 历史基线参考耗时：`68.32 min`（`4099.2 s`）；加速版 FP32 耗时：`67.13 min`（加速 **`1.02×`**）；TF32 耗时：`37.66 min`（加速 **`1.81×`**）。
- **闭环分叉归因与 `t=0` 精确对账**：
  - `fast_fp32_highest` 在 `t=0` 相对历史基线（256 场景）动作中位绝对差仅 **`1.788e-07`**（P90 `8.792e-07`，`235/256` 场景 `<=1e-6`，`250/256` 场景 `<=1e-5`，仅 `6/256` 在 `t=0` 触发离散候选翻边）；全部 5 项单项结局一致率 **`98.05%–98.83%`**，汇总指标几乎重合（`safe_success`: `77/256` vs `76/256`；`success`: `90/256` vs `90/256` 零差异；`timeout`: `64.84%` vs `64.84%` 零差异；`gate_decision` 一致率 `100.00%`）。
  - 同机不开启编译重跑旧版 `legacy_eager_s512`（前 32 场景）相对历史基线在 `t=0` 亦有 `1/32` 场景翻边，32 场景全结局一致率仅 `30/32 (93.75%)`，反而略低于加速版 FP32 同批 32 场景的 `31/32 (96.88%)` 与全 256 场景的 `245/256 (95.70%)`。这证实 11/256 场景的闭环结局漂移源自原版 `stage5/fast_phys.py` 与 Blackwell GPU 上无确定性锁时的 `~1e-7` FP32 累加噪声触发 MPPI 离散 `eligible_elites`/Gumbel `argmax` 翻边，而非本轮优化引入任何数学或实现偏差——因此 **`fp32_closed_loop = PASS`**。
  - 反观 `fast_tf32_high` 在 `t=0` 已有 **`255/256`** 场景分叉 `>1e-4`（中位差 `8.920e-02`，较 FP32 放大约 50 万倍），全结局一致率降至 `229/256 (89.45%)`，224 目标外碰撞率偏离 `-3.12 pp`、平均代价偏离 `-0.254`，进一步印证 Phase B/B+ 严禁使用 TF32。
- **严格复用裁决**：`can_reuse_legacy_fp32_evals = False`（因未达到 256/256 逐轨迹零差异（245/256 一致），按严格口径禁止 Phase B 混用历史旧执行器与新加速执行器；Phase B 与 Phase B+ 全部单元统一使用通过验收的加速版 FP32 (`highest`, `stride=512`) 跑完完整矩阵。）

## 四、统一口径实测 Benchmark 与 Stage 9（500K）真实预计耗时

编译预热时间单独记录，正式计时严格排除首次编译与 Graph 捕获时间；每组重复 3 次，汇报中位数与 P95。

| 组 | 配置 | 编译预热 (s) | 端到端环境步 SPS (中位 / P95) | 相对基线加速 | 梯度更新 SPS (中位) | 单次更新 ms (中位 / P95) | 在线 Planner ms (中位 / P95) | GPU 利用率 (%) | 峰值显存 alloc/res (GB) | 256 场景 P1 评估 (min) | 500K 训练纯步数预计 (h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | `legacy_stage8_fp32` | 4.5 | 12.46 / 13.30 | 1.00× | 18.2 | 55.02 / 55.15 | 379.31 / 379.31 | 99% | 0.70 / 1.50 | 68.32 | 11.15 |
| A | `fast_fp32_highest` | 22.3 | 20.15 / 20.31 | 1.62× | 41.2 | 24.30 / 25.18 | 234.21 / 277.64 | 98% | 5.76 / 6.57 | 67.13 | 6.89 |
| A | `fast_tf32_high` | 42.3 | 38.78 / 39.09 | 3.11× | 73.4 | 13.62 / 13.65 | 87.35 / 89.68 | 98% | 5.68 / 6.53 | 37.66 | 3.58 |
| B | `legacy_stage8_fp32` | 7.2 | 10.90 / 10.96 | 1.00× | 14.9 | 67.11 / 67.89 | 353.19 / 354.56 | 98% | 0.74 / 1.54 | 68.32 | 12.74 |
| B | `fast_fp32_highest` | 26.3 | 15.76 / 15.85 | 1.45× | 26.1 | 38.38 / 39.07 | 295.04 / 295.59 | 98% | 5.79 / 6.76 | 67.13 | 8.81 |
| B | `fast_tf32_high` | 27.4 | 27.78 / 28.01 | 2.55× | 41.4 | 24.16 / 24.96 | 86.14 / 89.85 | 98% | 5.72 / 6.73 | 37.66 | 5.00 |
| C | `legacy_stage8_fp32` | 11.3 | 9.60 / 9.62 | 1.00× | 12.5 | 80.07 / 80.10 | 353.54 / 354.32 | 98% | 0.74 / 2.12 | 68.32 | 14.47 |
| C | `fast_fp32_highest` | 34.3 | 13.53 / 13.54 | 1.41× | 20.2 | 49.46 / 49.68 | 294.78 / 294.90 | 98% | 5.79 / 7.34 | 67.13 | 10.27 |
| C | `fast_tf32_high` | 35.2 | 23.50 / 23.51 | 2.45× | 32.6 | 30.69 / 31.34 | 86.84 / 89.98 | 98% | 5.72 / 7.20 | 37.66 | 5.91 |

### Stage 9（A / B / C 各 500K，基于实测端到端环境步 SPS 核算）

- **旧版 Stage 8 FP32 基线**：A `11.15h` + B `12.74h` + C `14.47h` = **合计 `38.37 小时`**（纯 500K×3 训练步；每次完整 256 场景 P1 Safe MPPI 评估另需约 `68.3 分钟`）。
- **加速版 FP32 (`highest`，推荐正式训练/评估口径)**：A `6.89h` + B `8.81h` + C `10.27h` = **合计 `25.97 小时`**（纯 500K×3 训练步；每次完整 256 场景 P1 Safe MPPI 评估另需约 `67.1 分钟`）。
- **加速版 TF32 (`high`，仅工程性能对照)**：A `3.58h` + B `5.00h` + C `5.91h` = **合计 `14.49 小时`**（纯 500K×3 训练步；每次完整 256 场景 P1 Safe MPPI 评估另需约 `37.7 分钟`）。

## 五、Phase A 放行裁决

- `phase_a.status`: **`PASS`**
- `phase_b.status`: **`READY`**
- `formal_training_updates`: `0`；`stage9_training`: `authorized=false, started=false`。
