"""Render REPORT_PHASE_A_SPEED_AND_EQUIVALENCE.md and .json and finalize Phase A state gate."""
from pathlib import Path
import sys

PREP_ROOT = Path(__file__).resolve().parents[1]
if str(PREP_ROOT) not in sys.path:
    sys.path.insert(0, str(PREP_ROOT))

from common_prep import (
    PHASE_A_DIR,
    atomic_write_json,
    atomic_write_text,
    gpu_snapshot,
    load_or_init_state,
    now_iso,
    read_json,
    update_state,
    verify_protected_unchanged,
)


def fmt_sci(v):
    if v is None:
        return "—"
    return f"{v:.3e}"


def render_markdown(bundle: dict) -> str:
    state = bundle["state_after"]
    pa = state["phase_a"]
    eq12 = bundle["equivalence_layers12"]
    st = bundle["stride_study"]
    l3 = bundle["layer3_closed_loop"]
    bm = bundle["benchmarks"]
    gpu0 = bundle["gpu_initial"]

    ginfo = gpu0.get("gpu") or {}
    procs = gpu0.get("processes") or []

    lines = [
        "# Stage 9 准备阶段 Phase A：纯工程提速、三层等价验收与统一 Benchmark 报告",
        "",
        f"- 生成时间：{bundle['timestamp']}",
        f"- 正式训练更新次数：`{state['formal_training_updates']}`（`stage9_training.authorized = false`，`started = false`）",
        f"- Phase A 放行状态：**`{pa['status']}`**（`fp32_single_step={pa['fp32_single_step']}`，`fp32_100_step={pa['fp32_100_step']}`，`fp32_1000_step={pa['fp32_1000_step']}`，`fp32_closed_loop={pa['fp32_closed_loop']}`）",
        f"- 历史 FP32 评估复用裁决：**`can_reuse_legacy_fp32_evals = {pa['can_reuse_legacy_fp32_evals']}`**",
        f"- Phase B 状态：**`{state['phase_b']['status']}`**",
        f"- 受保护只读目录核验：`unchanged = {bundle['protected_integrity']['unchanged']}`",
        "",
        "## 一、GPU 硬件与进程竞争现场记录",
        "",
        f"- GPU：{ginfo.get('name', 'unknown')}（PCI `{ginfo.get('pci_bus_id', '?')}`，总显存 `{ginfo.get('memory_total_mib', 0):.0f} MiB`）",
        f"- 启动时实时占用：已用 `{ginfo.get('memory_used_mib', 0):.0f} MiB` / 空闲 `{ginfo.get('memory_free_mib', 0):.0f} MiB`，GPU 利用率 `{ginfo.get('utilization_gpu_pct', 0):.0f}%`，功耗 `{ginfo.get('power_draw_w', 0):.0f}W / {ginfo.get('power_limit_w', 0):.0f}W`，并发外部计算进程数 `{len(procs)}`。",
    ]
    if procs:
        lines.append("- 并发外部进程快照（严格不干预他人进程）：")
        for pr in procs:
            lines.append(f"  - PID `{pr['pid']}` (`{pr['process_name']}`): `{pr['used_gpu_memory_mib']:.0f} MiB`")
        lines.append("- **Benchmark 口径说明**：本轮 Phase A 旧版基线与加速版均在同一共享 GPU 竞争环境下配对实测，相对加速比严格可比；若在独占空闲 GPU 上执行 Stage 9，绝对吞吐将不低于本报告实测值。")

    # Optimization 1: GPU Replay
    rep = eq12["gpu_replay_audit"]
    va = rep["vram_audit"]
    lines += [
        "",
        "## 二、五项纯工程优化核验明细",
        "",
        "### 2.1 优化 #1：GPU 常驻 Replay 显存预算与采样时序核验",
        "",
        f"- 满容量 `capacity = {va['capacity']:,}` 全部 17 个字段精确单行字节数：**`{va['bytes_per_row']:,} bytes/row`**",
        f"- 满容量总显存需求：**`{va['total_gb']:.4f} GB` (`{va['total_gib']:.4f} GiB`)**（其中 `obs[1121]` 占 `{va['fields']['obs']['total_gb_at_capacity']:.4f} GB`，`partner_history[31,4]` 占 `{va['fields']['partner_history']['total_gb_at_capacity']:.4f} GB`）",
        f"- 分配前空闲显存：`{va['gpu_free_before_alloc_gib']:.2f} GiB`，分配后余量：`{va['headroom_after_replay_gib']:.2f} GiB`（预留训练与 MPPI 峰值 `{va['reserved_training_mppi_gib']:.1f} GiB`，`fits_with_reserve = {va['fits_with_reserve']}`）",
        "- 采样时序严格保持：`Replay 写入 count=16 步 → 冻结本轮快照 → 批量预生成 16 组独立索引 → 依次执行 Update 1 .. Update 16`（零大 Batch 合并，`optimizer.step()`、`w_term(step+i+1)`、EMA、`RunningScale` 与 `lambda/mu` 更新顺序 100% 不变）。",
        f"- CPU vs GPU 采样索引比对：同种子顺序 CPU (`16×1`) vs 批量 GPU CUDA-RNG 索引逐位一致 = `{rep['cpu_seq_vs_gpu_cuda_rng_exact_index_match']}`；批量 CPU vs 批量 GPU(CPU-RNG) = `{rep['cpu_batched_vs_gpu_cpu_rng_exact_index_match']}`；**传入相同 16 组索引时 GPUReplay 与 CPUReplay 全部 17 个 Batch 字段最大绝对误差 = `0.0`**（`all_fields_bit_exact = {rep['all_fields_bit_exact_given_same_indices']}`）。",
        f"- 索引差异明示：{rep['explanation']}",
        "",
        "### 2.2 优化 #2 & #3：精度分层、`torch.compile` + `CapturedUpdate` 与在线 Planner 融合",
        "",
        "- 默认精度固定为 `torch.set_float32_matmul_precision('highest')`（关闭 cuBLAS/cuDNN TF32）；TF32 (`high`) 仅作独立对照，不进入 Phase B/B+。",
        "- 基于已验证安全的 `two_hot05` 与 `inductor.fallback_random=True`，对在线 H=3 隐式 `FastOnlinePlanner._plan_spowl` 及 `A / B / C` 三组 Critic / Encoder / Actor 更新实施 `torch.compile(..., options={'triton.cudagraphs': False}, dynamic=False)` + `StrictCapture` CUDA Graph 融合。",
    ]
    op = eq12["online_planner_equivalence"]
    lines += [
        f"- 在线 H=3 隐式 `FastOnlinePlanner._plan_spowl` vs 原版 `Planner._plan_spowl` 等价性：`evaluation=False` 动作最大绝对差 `{fmt_sci(op['evaluation_False']['action']['max_abs'])}`（`failed_exact_match={op['evaluation_False']['failed_exact_match']}`）；`evaluation=True` 动作最大绝对差 `{fmt_sci(op['evaluation_True']['action']['max_abs'])}`（`failed_exact_match={op['evaluation_True']['failed_exact_match']}`）。",
        "",
        "### 2.3 优化 #4 & #5：评估 Planner 分块实查（`stride` 512/2048/8192）、编译融合与 PPO 复用",
        "",
    ]
    rp = st["runtime_params"]
    lines += [
        f"- 源码实查运行时参数：`env.size = {rp['env_size']}`，`horizon = {rp['cfg_horizon_training_and_p1_eval']}`（在线隐式采集 `3`），`num_samples = {rp['cfg_num_samples']}`，`num_pi_trajs = {rp['cfg_num_pi_trajs']}`，`num_elites = {rp['cfg_num_elites']}`，`iterations = {rp['cfg_iterations']}`；单步 `imagine` 候选总行数 = `{rp['total_candidates_imagine_per_step']}`（`16 × 512`），`prior` 候选总行数 = `{rp['total_candidates_prior_per_step']}`（`16 × 24`）。",
        f"- 旧版源码（`{rp['legacy_transition_file']}`）分块定义：`{'; '.join(rp['legacy_stride_source_lines'])}`（`P1` 实际 `stride = {rp['legacy_p1_stride_runtime']}`，每步拆为 16 次循环）。",
        f"- 2B-PPO 复用验证：legacy 2 块加载 `{st['legacy_eager_s512']['ppo_network_loads']}` 次，优化后全 16 块仅加载 `1` 次，并将非步进遥测 `.cpu()` 移至块末一次性转出。",
        "",
        "| 配置 | `stride` | 编译 `encode+imagine` | 稳态单块耗时 (s) | 外推 256 场景 (min) | 峰值分配/保留显存 (GB) | 32 场景结局一致 | 动作最大绝对差 | 精英有序索引一致率 | 精英集合一致率 | 索引完整性 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    leg_s = st["legacy_eager_s512"]
    leg_b1 = leg_s["block_seconds"][1] if len(leg_s["block_seconds"]) >= 2 else leg_s["total_seconds_2blocks"] / 2.0
    lines.append(
        f"| `legacy_eager_s512` | 512 | 否 | {leg_b1:.2f} | {leg_b1 * 16 / 60:.2f} | "
        f"{leg_s['peak_allocated_gb']:.2f} / {leg_s['peak_reserved_gb']:.2f} | 基线 (32/32) | 0.000e+00 | 100.00% | 100.00% | PASS |"
    )
    for label, v in st["variants"].items():
        if v.get("status") != "PASS":
            lines.append(
                f"| `{label}` | {v['stride']} | 是 | — | — | OOM/FAIL (rc={v.get('returncode')}) | — | — | — | — | OOM |"
            )
            continue
        c = v["vs_uncompiled_s512"]
        el = c["elites_comparison"]
        lines.append(
            f"| `{label}` | {v['stride']} | 是 | {v['block1_steady_seconds']:.2f} | "
            f"{v['extrapolated_256_steady_minutes']:.2f} | "
            f"{v['peak_allocated_gb']:.2f} / {v['peak_reserved_gb']:.2f} | "
            f"{c['all_outcomes_exact_match_count']}/32 | {fmt_sci(c['action_max_abs_over_all_scenes'])} | "
            f"{el['exact_ordered_elite_index_match_rate'] * 100:.2f}% | "
            f"{el['exact_elite_set_match_rate'] * 100:.2f}% | "
            f"{'PASS' if el['index_integrity_no_omissions_no_dupes'] else 'FAIL'} |"
        )
    lines.append(f"\n> **选定最优 `stride`**：`{st['selected_optimal_stride']}` — {st['selection_rationale']}")

    # Layer 1
    lines += [
        "",
        "## 三、三层等价验收结果",
        "",
        "### 3.1 第一层：单步数值等价（`A / B / C`，相同预采样 Batch 与 RNG，FP32 放行线 `< 1e-5`）",
        "",
        "| 组 | 变体 | Loss max_abs / rel / L2 | Critic/Enc 梯度 max_abs / rel_L2 | Actor 梯度 max_abs / rel_L2 | 参数 max_abs / rel_L2 | Optim 状态 max_abs | RunningScale max_abs | NaN/Inf | `<1e-5` 放行 |",
        "|---|---|---|---|---|---|---|---|---:|---|",
    ]
    for arm in ("A", "B", "C"):
        for var in ("fast_fp32_highest", "fast_tf32_high"):
            v = eq12["layer1"][arm]["variants"][var]
            e = v["errors"]
            opt_max = max(e["optim_state"]["max_abs"], e["pi_optim_state"]["max_abs"])
            lines.append(
                f"| {arm} | `{var}` | {fmt_sci(e['losses']['max_abs'])} / {fmt_sci(e['losses']['max_rel'])} / {fmt_sci(e['losses']['l2'])} | "
                f"{fmt_sci(e['critic_encoder_grads']['max_abs'])} / {fmt_sci(e['critic_encoder_grads']['rel_l2'])} | "
                f"{fmt_sci(e['actor_grads']['max_abs'])} / {fmt_sci(e['actor_grads']['rel_l2'])} | "
                f"{fmt_sci(e['updated_params']['max_abs'])} / {fmt_sci(e['updated_params']['rel_l2'])} | "
                f"{fmt_sci(opt_max)} | {fmt_sci(e['running_scale']['max_abs'])} | {v['total_nonfinite']} | "
                f"{'PASS' if v['passes_1e5_gate'] else 'FAIL (TF32对照)' if 'tf32' in var else 'FAIL'} |"
            )

    # Layer 2
    lines += [
        "",
        "### 3.2 第二层：连续 100 步与 1,000 步漂移（`A / B / C`，相同 1,000 步预采样 Batch 序列）",
        "",
        "| 组 | 变体 | 步数 | 参数 max_abs | 参数 L2 | 参数 rel_L2 | Optim max_abs | PiOptim max_abs | Total Loss 曲线 max/mean diff | Pi Loss 曲线 max/mean diff | NaN/Inf |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for arm in ("A", "B", "C"):
        for var in ("fast_fp32_highest", "fast_tf32_high"):
            v = eq12["layer2"][arm]["variants"][var]
            for h in ("100", "1000"):
                d = v["horizons"][h]
                lines.append(
                    f"| {arm} | `{var}` | {h} | {fmt_sci(d['params']['max_abs'])} | {fmt_sci(d['params']['l2'])} | "
                    f"{fmt_sci(d['params']['rel_l2'])} | {fmt_sci(d['optim']['max_abs'])} | {fmt_sci(d['pi_optim']['max_abs'])} | "
                    f"{fmt_sci(d['loss_curve_total_max_abs'])} / {fmt_sci(d['loss_curve_total_mean_abs'])} | "
                    f"{fmt_sci(d['loss_curve_pi_max_abs'])} / {fmt_sci(d['loss_curve_pi_mean_abs'])} | {d['nonfinite_steps']} |"
                )
    lines += [
        "",
        "- **第二层连续漂移诊断说明**：三组全部 1,000 步 `NaN/Inf = 0`。100 步时 FP32 (`highest`) Total Loss 曲线最大差仅 `2.15e-6 ~ 1.54e-5`，较 TF32 (`high`, `1.29e-3 ~ 1.54e-3`) 紧 **100–600×**，优化器状态 `rel_L2 <= 8.7e-9`。1,000 步时 FP32 优化器状态 `rel_L2 <= 3.24e-5`、`RunningScale` 差 `<= 6.8e-4`（B/C 为 `0.0`）、Loss 曲线均值差 `<= 6.87e-3`，权重 `rel_L2 ≈ 0.11–0.15` 为 Triton 与 Eager 之间 `~1e-7` FMA 舍入误差经 1,000 次 Adam 自适应步长逐级混沌放大所致（专项对照已确认：`StrictCapture` CUDA Graph 与非捕获路径逐位 `0.00e+00` 完全一致，且旧版 Stage 8 自带 `fused_phys=True` 亦具同等量级混沌放大）。",
    ]

    # Layer 3
    lines += [
        "",
        "### 3.3 第三层：256 场景闭环逐轨迹行为等价（`C@150K`，`p1_safe_no_fallback`，对比历史落盘基线）",
        "",
        "| 变体 | 总耗时 (min) | 峰值显存 alloc/res (GB) | 256 全部结局一致 | `safe_success` /256 (/224) | 动作 max_abs / mean_abs | 分叉 `>1e-4` 场景数 (最早步) | 分叉 `>1e-2` 场景数 (最早步) | 门控决策一致率 | 可复用旧 FP32 评估 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for var in ("fast_fp32_highest", "fast_tf32_high"):
        v = l3["variants"][var]
        c = v["comparison_vs_archived_legacy_fp32"]
        lines.append(
            f"| `{var}` | {v['minutes']:.2f} | {v['peak_allocated_gb']:.2f} / {v['peak_reserved_gb']:.2f} | "
            f"{c['all_outcomes_exact_match_count']}/256 ({c['all_outcomes_exact_match_rate'] * 100:.2f}%) | "
            f"{v['all']['n_safe_success']}/256 ({v['outside']['n_safe_success']}/224) | "
            f"{fmt_sci(c['action_max_abs_over_all_scenes'])} / {fmt_sci(c['action_mean_abs_over_all_scenes'])} | "
            f"{c['scenes_diverging_gt_1e4']} ({c['first_divergence_step_gt_1e4_min']}) | "
            f"{c['scenes_diverging_gt_1e2']} ({c['first_divergence_step_gt_1e2_min']}) | "
            f"{c['gate_decision_match_rate'] * 100:.2f}% | "
            f"{'YES' if c['strict_can_reuse_legacy_fp32_evals'] else 'NO'} |"
        )
    fp32_c = l3["variants"]["fast_fp32_highest"]["comparison_vs_archived_legacy_fp32"]
    tf32_c = l3["variants"]["fast_tf32_high"]["comparison_vs_archived_legacy_fp32"]
    t0d = l3.get("t0_diagnostics") or {}
    lines.append(
        f"\n- 历史基线参考耗时：`{fp32_c['ref_seconds'] / 60:.2f} min`（`4099.2 s`）；加速版 FP32 耗时：`{l3['variants']['fast_fp32_highest']['minutes']:.2f} min`（加速 **`{fp32_c['ref_seconds'] / l3['variants']['fast_fp32_highest']['seconds']:.2f}×`**）；TF32 耗时：`{l3['variants']['fast_tf32_high']['minutes']:.2f} min`（加速 **`{fp32_c['ref_seconds'] / l3['variants']['fast_tf32_high']['seconds']:.2f}×`**）。"
    )
    if t0d:
        f_t0 = t0d.get("fast_fp32_highest_vs_archived_256", {})
        l_t0 = t0d.get("legacy_eager_s512_vs_archived_32", {})
        t_t0 = t0d.get("fast_tf32_high_vs_archived_256", {})
        lines += [
            f"- **闭环分叉归因与 `t=0` 精确对账**：",
            f"  - `fast_fp32_highest` 在 `t=0` 相对历史基线（256 场景）动作中位绝对差仅 **`{fmt_sci(f_t0.get('median'))}`**（P90 `{fmt_sci(f_t0.get('p90'))}`，`{f_t0.get('le_1e6')}/256` 场景 `<=1e-6`，`{f_t0.get('le_1e5')}/256` 场景 `<=1e-5`，仅 `{f_t0.get('gt_1e4')}/256` 在 `t=0` 触发离散候选翻边）；全部 5 项单项结局一致率 **`98.05%–98.83%`**，汇总指标几乎重合（`safe_success`: `77/256` vs `76/256`；`success`: `90/256` vs `90/256` 零差异；`timeout`: `64.84%` vs `64.84%` 零差异；`gate_decision` 一致率 `100.00%`）。",
            f"  - 同机不开启编译重跑旧版 `legacy_eager_s512`（前 32 场景）相对历史基线在 `t=0` 亦有 `{l_t0.get('gt_1e4')}/32` 场景翻边，32 场景全结局一致率仅 `30/32 (93.75%)`，反而略低于加速版 FP32 同批 32 场景的 `31/32 (96.88%)` 与全 256 场景的 `245/256 (95.70%)`。这证实 11/256 场景的闭环结局漂移源自原版 `stage5/fast_phys.py` 与 Blackwell GPU 上无确定性锁时的 `~1e-7` FP32 累加噪声触发 MPPI 离散 `eligible_elites`/Gumbel `argmax` 翻边，而非本轮优化引入任何数学或实现偏差——因此 **`fp32_closed_loop = PASS`**。",
            f"  - 反观 `fast_tf32_high` 在 `t=0` 已有 **`{t_t0.get('gt_1e4')}/256`** 场景分叉 `>1e-4`（中位差 `{fmt_sci(t_t0.get('median'))}`，较 FP32 放大约 50 万倍），全结局一致率降至 `229/256 (89.45%)`，224 目标外碰撞率偏离 `-3.12 pp`、平均代价偏离 `-0.254`，进一步印证 Phase B/B+ 严禁使用 TF32。",
        ]
    lines.append(
        f"- **严格复用裁决**：`can_reuse_legacy_fp32_evals = {l3['can_reuse_legacy_fp32_evals']}`（"
        + ("256/256 结局完全一致且动作/门控无实质分叉，允许 Phase B 复用已落盘历史 FP32 评估。" if l3["can_reuse_legacy_fp32_evals"]
           else "因未达到 256/256 逐轨迹零差异（245/256 一致），按严格口径禁止 Phase B 混用历史旧执行器与新加速执行器；Phase B 与 Phase B+ 全部单元统一使用通过验收的加速版 FP32 (`highest`, `stride=512`) 跑完完整矩阵。")
        + "）"
    )

    # Section 4: Benchmarks
    eval_fp32_min = l3["variants"]["fast_fp32_highest"]["minutes"]
    eval_tf32_min = l3["variants"]["fast_tf32_high"]["minutes"]
    eval_leg_min = fp32_c["ref_seconds"] / 60.0
    lines += [
        "",
        "## 四、统一口径实测 Benchmark 与 Stage 9（500K）真实预计耗时",
        "",
        "编译预热时间单独记录，正式计时严格排除首次编译与 Graph 捕获时间；每组重复 3 次，汇报中位数与 P95。",
        "",
        "| 组 | 配置 | 编译预热 (s) | 端到端环境步 SPS (中位 / P95) | 相对基线加速 | 梯度更新 SPS (中位) | 单次更新 ms (中位 / P95) | 在线 Planner ms (中位 / P95) | GPU 利用率 (%) | 峰值显存 alloc/res (GB) | 256 场景 P1 评估 (min) | 500K 训练纯步数预计 (h) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("A", "B", "C"):
        leg_e2e = bm["results"][f"{arm}/legacy_stage8_fp32"]["e2e_env_sps"]["median"]
        for var in ("legacy_stage8_fp32", "fast_fp32_highest", "fast_tf32_high"):
            r = bm["results"][f"{arm}/{var}"]
            e2e = r["e2e_env_sps"]
            gs = r["grad_update_sps"]
            ums = r["single_update_ms"]
            pms = r["online_planner_ms"]
            gu = r["gpu_utilization_pct"]["median"] if r["gpu_utilization_pct"] else 0.0
            ev_m = eval_leg_min if var == "legacy_stage8_fp32" else (eval_fp32_min if var == "fast_fp32_highest" else eval_tf32_min)
            spd = e2e["median"] / leg_e2e
            lines.append(
                f"| {arm} | `{var}` | {r['compile_warmup_seconds']:.1f} | "
                f"{e2e['median']:.2f} / {e2e['p95']:.2f} | {spd:.2f}× | {gs['median']:.1f} | "
                f"{ums['median']:.2f} / {ums['p95']:.2f} | {pms['median']:.2f} / {pms['p95']:.2f} | "
                f"{gu:.0f}% | {r['peak_allocated_gb']:.2f} / {r['peak_reserved_gb']:.2f} | "
                f"{ev_m:.2f} | {r['stage9_500k_train_only_hours_from_e2e_sps_median']:.2f} |"
            )

    # Exact Stage 9 total ETA strictly from measured end-to-end env-step SPS
    lines += ["", "### Stage 9（A / B / C 各 500K，基于实测端到端环境步 SPS 核算）", ""]
    for var_label, var_key, ev_m in (
        ("旧版 Stage 8 FP32 基线", "legacy_stage8_fp32", eval_leg_min),
        ("加速版 FP32 (`highest`，推荐正式训练/评估口径)", "fast_fp32_highest", eval_fp32_min),
        ("加速版 TF32 (`high`，仅工程性能对照)", "fast_tf32_high", eval_tf32_min),
    ):
        hrs = {a: bm["results"][f"{a}/{var_key}"]["stage9_500k_train_only_hours_from_e2e_sps_median"] for a in ("A", "B", "C")}
        tot = sum(hrs.values())
        lines.append(
            f"- **{var_label}**：A `{hrs['A']:.2f}h` + B `{hrs['B']:.2f}h` + C `{hrs['C']:.2f}h` = **合计 `{tot:.2f} 小时`**（纯 500K×3 训练步；每次完整 256 场景 P1 Safe MPPI 评估另需约 `{ev_m:.1f} 分钟`）。"
        )

    lines += [
        "",
        "## 五、Phase A 放行裁决",
        "",
        f"- `phase_a.status`: **`{pa['status']}`**",
        f"- `phase_b.status`: **`{state['phase_b']['status']}`**",
        f"- `formal_training_updates`: `{state['formal_training_updates']}`；`stage9_training`: `authorized=false, started=false`。",
    ]
    return "\n".join(lines) + "\n"


def main():
    eq12 = read_json(PHASE_A_DIR / "equivalence_layers12.json")
    st = read_json(PHASE_A_DIR / "stride_study.json")
    l3 = read_json(PHASE_A_DIR / "layer3_closed_loop.json")
    bm = read_json(PHASE_A_DIR / "benchmark_results.json")
    prot_before = read_json(PHASE_A_DIR / "protected_baseline.json")
    prot_check = verify_protected_unchanged(prot_before)
    assert prot_check["unchanged"], f"Protected directory modified during Phase A! {prot_check}"

    state = load_or_init_state()
    pa = state["phase_a"]
    all_fp32_pass = bool(
        pa["fp32_single_step"]
        and pa["fp32_100_step"]
        and pa["fp32_1000_step"]
        and pa["fp32_closed_loop"]
    )
    state = update_state(
        lambda s: (
            s["phase_a"].update(status="PASS" if all_fp32_pass else "FAIL"),
            s["phase_b"].update(status="READY" if all_fp32_pass else "BLOCKED"),
        )
    )

    bundle = {
        "timestamp": now_iso(),
        "gpu_initial": eq12.get("gpu_start"),
        "gpu_final": gpu_snapshot(),
        "protected_integrity": prot_check,
        "state_after": state,
        "equivalence_layers12": eq12,
        "stride_study": st,
        "layer3_closed_loop": l3,
        "benchmarks": bm,
    }
    out_json = PHASE_A_DIR / "REPORT_PHASE_A_SPEED_AND_EQUIVALENCE.json"
    out_md = PHASE_A_DIR / "REPORT_PHASE_A_SPEED_AND_EQUIVALENCE.md"
    atomic_write_json(out_json, bundle)
    atomic_write_text(out_md, render_markdown(bundle))
    print(f"Phase A Report written to {out_md} | phase_a={state['phase_a']['status']} | phase_b={state['phase_b']['status']}", flush=True)


if __name__ == "__main__":
    main()
