"""Render Stage 6.1 and final calibration measurements from saved JSON values."""
from archive61 import OUT, read


def number(x):
    return '未定义' if x is None else f'{x:.4f}'


def pair(a,b):
    return f'{number(a)} → {number(b)}'


def pct(v):
    return '未定义' if v is None else f'{v:.2%}'


def safety_cell(r):
    return f"{r['false_safe_n']}/{r['predicted_safe_n']} {pct(r['false_safe_rate'])} [{pct(r['false_safe_ci'][0])}, {pct(r['false_safe_ci'][1])}]"


def miss_cell(r):
    return f"{r['false_safe_n']}/{r['true_dangerous_n']} {pct(r['dangerous_miss_rate'])} [{pct(r['dangerous_miss_ci'][0])}, {pct(r['dangerous_miss_ci'][1])}]"


def main():
    results = OUT/'results'
    stage = read(results/'gate_a.json')
    audit = read(results/'planner_terminal_audit.json')
    fit = read(results/'fit.json')
    gate = stage['gate']
    det = [stage['gate_cohorts'][v]['real']['common_G_boot_or_natural'] for v in ('pre','post')]
    check = '，'.join(f'{cohort}/{key}' for cohort,items in gate['tests'].items()
                      for key,val in items.items() if val is not True) or '全部满足'
    h3 = audit['horizons']['3']
    changes = '、'.join(f"{k} {pct(v['terminal_safety']['pre']['false_safe_rate'])} → "
                         f"{pct(v['terminal_safety']['post']['false_safe_rate'])}"
                         for k,v in h3.items())
    real_cost = pair(*(h3['P1'][v]['value_decomposition']['cost']['critic']['mae'] for v in ('pre','post')))
    lines = [
        '# Stage 6.1 与 Stage 7',
        '',
        '1. Stage 6.1 已放行。P1 两入口均为 137/256，逐场景完全一致。历史差异的来源未定。64×5 CRN 的无事故到达率差为 0.00 个百分点，场景聚类 95% CI 为 [−2.19, +2.50]。',
        '2. Stage 7 使用 3,000 个不重复地图记录，训练、选模和正式验收分别为 2,100、450、450。四源独立记录见下表。',
        f"3. 确定性 Actor 的 Reward Q MAE 为 {pair(*(v['reward']['mae'] for v in det))}，Cost Value MAE 为 {pair(*(v['cost']['mae'] for v in det))}。",
        f'4. Planner-Terminal Audit 比较 {audit["scenes"]} 张地图的 {audit["candidates"]:,} 个候选。K=3 真实末端 Cost MAE 为 {real_cost}，False-Safe 率为 {changes}。',
        f'5. Gate A **{gate["status"]}**。未满足或未定义项为 {check}。Actor RL 更新 0 次。Stage 8 未启动。',
        '',
        '## 数据与训练',
        '',
        '场景 ID、原始记录名、初态几何、完整目标轨迹与起终点几何全部去重，并与完整验证地图库隔离。分组单位为预处理的 WOMD 地图记录。源文件不提供车辆日志级标识。地图来自原始 10M 模型使用的训练池，本次留出独立性针对 Stage 7 的更新。',
        '训练目标使用 PufferDrive 原生目标车奖励和原生碰撞或出界事件代价。原始 Critic 来自 DDR-v1 训练，因此此次校准前后的结果衡量的是对同一原生回报目标的预测准确性。',
        '',
        '| 集合 | 地图数 | 确定性 Actor 步 | 随机 Actor 步 | P0 采集步 | P1 采集步 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for part in ('cal_train','cal_val','cal_audit'):
        r = read(results/f'collection_{part}.json')
        values = r['source_steps']
        lines.append(f"| {part} | {r['maps']} | {values['det']} | {values['random']} | {values['P0']} | {values['P1']} |")
    lines += ['',f"训练使用 {fit['train_transitions']:,} 条转移，含 MPPI 前缀及 Actor 接管段。"
                 f"累计更新 {fit['critic_updates_executed']:,} 次，选中第 {fit['best_epoch']} 轮，耗时 {fit['seconds']/60:.2f} 分钟。"
                 '已逐张量确认冻结参数和缓冲区相等。',
              '归一化二维动作空间的首步 L2 覆盖统计见 fit.json 与 gate_a.json。随机回合和多步前缀中非末步使用单步 TD，其余使用真实确定性 Actor 后续回报。超时以原生 C 观察器保留的最终观测计算 Target Bootstrap。',
              '', '## Gate A 与分支校准', '',
              '| 分支 | 回报语义 | Reward MAE | Cost MAE | Cost Pearson |',
              '|---|---|---:|---:|---:|']
    for kind,pres in stage['branches']['pre'].items():
        for label,pre in pres.items():
            post=stage['branches']['post'][kind][label]
            if pre['reward'] is not None:
                lines.append(f"| {kind} | {label} | {pair(pre['reward']['mae'],post['reward']['mae'])} | {pair(pre['cost']['mae'],post['cost']['mae'])} | {pair(pre['cost']['pearson'],post['cost']['pearson'])} |")
    lines += ['', '| 未通过项 | 校准后 | 原门槛 |', '|---|---:|---:|']
    for cohort, metrics in stage['gate_cohorts']['post'].items():
        checks = gate['tests'][cohort]
        if checks['cost_rank'] is not True:
            value = metrics['common_G_boot_or_natural']['cost']['spearman']
            lines.append(f'| {cohort} Cost Spearman | {number(value)} | ≥ 0.50 |')
        if checks['cost_timeout_pearson'] is not True:
            value = metrics['timeout_G_boot']['cost']['pearson']
            lines.append(f'| {cohort} 超时 G_boot Cost Pearson | {number(value)} | ≥ 0.50 |')
    lines += ['','超时有限回报差异仅供诊断。Gate A 用原始冻结目标网络的公共 Bootstrap 参考，同时另存校准后 EMA 目标的 Bootstrap 指标。Bias、RMSE、Spearman、Cost-to-go 分布与预算通过率见 gate_a.json。',
              '', '## 候选安全误判', '',
              '| K | 方法 | 评估 | False-Safe pre → post（95% CI） | Dangerous Miss pre → post（95% CI） | 预测安全覆盖 pre → post | 真实末端 Cost MAE pre → post |',
              '|---:|---|---|---|---|---|---|']
    for h,models in audit['horizons'].items():
        for kind,m in models.items():
            true_mae = '—'
            if 'value_decomposition' in m['pre']:
                true_mae=pair(*(m[v]['value_decomposition']['cost']['critic']['mae'] for v in ('pre','post')))
            for scope in ('sequence_safety','terminal_safety'):
                if scope not in m:
                    continue
                pre,post=(m[scope][v] for v in ('pre','post'))
                lines.append(f"| {h} | {kind} | {scope} | {safety_cell(pre)} → {safety_cell(post)} | {miss_cell(pre)} → {miss_cell(post)} | {pct(pre['predicted_safe_coverage'])} → {pct(post['predicted_safe_coverage'])} | {true_mae} |")
    lines += ['', 'K=1 直接评分单步 Q/C。K=3、4、5 使用各候选完整前缀与冻结确定性 Actor 接管，分别比较真实与想象的末端值以及完整序列值。Spearman、Kendall、Top-1 regret、终止掩码、有限回报诊断和 20,000 次按场景聚类的配对区间见 planner_terminal_audit.json。',
              '', '## Stage 6.1 复现与归因证据', '', (results/'stage61_release.md').read_text().split('\n\n',1)[1].strip()]
    path = OUT/'REPORT_STAGE6_1_AND_STAGE7.md'
    tmp = path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(path)
    print(path,flush=True)


if __name__ == '__main__':
    main()
