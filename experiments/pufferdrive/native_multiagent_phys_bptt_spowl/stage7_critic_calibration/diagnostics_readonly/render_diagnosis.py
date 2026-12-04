from pathlib import Path
import csv
import json

OUT = Path(__file__).resolve().parent
STAGE = OUT.parent
NAMES = ('cal_train','cal_val','cal_audit')
SOURCE = ('det','random','P0','P1')


def read(path):
    return json.loads(path.read_text())


def f(x, digits=3):
    return '未定义' if x is None else f'{x:.{digits}f}'


def pct(x):
    return '未定义' if x is None else f'{x:.2%}'


def interval(v,digits=3):
    return '['+', '.join(f(a,digits) for a in v)+']'


def pair(a,b,digits=3):
    return f'{f(a,digits)} → {f(b,digits)}'


def display(metric):
    return (f"{pair(metric['pre'],metric['post'])} · "
            f"{f(metric['delta'])} {interval(metric['delta_ci'])}")


def matched_pct(v):
    a,b = v['ci']
    return f"{v['value']*100:+.2f} pp [{a*100:+.2f}, {b*100:+.2f}]"


def add_table(lines,headers,rows):
    lines.extend(['','| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |'])
    lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows)
    lines.append('')


def epoch_table(fit,report):
    heads = ('epoch','train_reward','train_cost','train_total','val_reward','val_cost','val_total',
             'adam_lr_by_source','cumulative_ema_per_target','Q_gap_rel','C_gap_rel','grad_norm',
             'MC_epoch_loss','TD_epoch_loss','det_epoch_loss','random_epoch_loss','P0_epoch_loss','P1_epoch_loss')
    gap = read(OUT/'target_parameter_gaps.json')['epoch_2']
    missing = '数据缺失'
    rows = []
    for row in fit['curve']:
        e,t,v = row['epoch'],row['train'],row['cal_val']
        rows.append([e,*t,sum(t),*v,sum(v),.0003,row['updates'],
                     gap['Q']['relative_l2'] if e==2 else missing,
                     gap['C']['relative_l2'] if e==2 else missing,*([missing]*7)])
    with (OUT/'epoch_diagnostics.csv').open('w',newline='') as fobj:
        writer = csv.writer(fobj)
        writer.writerow(heads)
        writer.writerows(rows)
    add_table(report,('轮','训练 Q CE','训练 C CE','训练合计','验证 Q CE','验证 C CE','验证合计','每套 Target 累计 EMA'),
        [[r[0],*[f(v,6) for v in r[1:7]],r[8]] for r in rows])


def main():
    fit = read(STAGE/'results/fit.json')
    gate = read(STAGE/'results/gate_a.json')
    cost = read(OUT/'cost_distributions.json')
    audit = read(OUT/'candidate_diagnostics.json')
    gaps = read(OUT/'target_parameter_gaps.json')
    terminal = audit['design_cells']['3_terminal']['P1']
    p1 = terminal['metrics']
    decomposition = terminal['coverage_decomposition']
    names = ('all','det','random','P0','P1')
    report = [
        '# Stage 7 Critic Calibration 失败原因定点诊断','',
        '1. 第 2 轮由固定参考下的确定性 Actor MC 验证 CE 选中。验证集没有 one-step TD；第 3–7 轮验证 CE 连续变差。现有存档无法判断使用其他参考或 Gate 指标是否会选中后续轮次。',
        '2. Cost 零值样本的预测抬升推高了条件 MAE。总 MAE 的变化依赖回报口径，在正式 Gate 参考下还需单独核对非零样本。',
        '3. 候选排序、Top-1 真实 Cost 和无阈值判别力均缺少稳定改善的证据。P1 的 K=3 危险漏报下降主要来自安全覆盖率下降。',
        '4. 两套 Target 均每次优化后更新。第 2 轮在线与 EMA Target 参数相对距离略小于 10M 起点，逐轮距离和梯度范数没有记录。',
        '5. Gate A 失败与 Cost 排序和超时相关性直接相连。早停指标与 Gate 存在错位，但无法把失败唯一归因于训练预算、标签语义或冻结 Encoder 的容量。',
        '', '## 1. 第 2 轮早停的证据链',
        '',
        '校准使用确定性 Actor 的真实 MC 轨迹，超时加原始 10M Target 尾值。训练前固定验证标签。以 Q 与 C 两项五头 two-hot CE 的和选最小值，只有严格降低才保存。第 2 轮之后连续 5 轮无改善，因此在第 7 轮停止。模型文件保存的是第 2 轮、3,636 次更新时的参数，全程执行 12,726 次更新。',
    ]
    epoch_table(fit,report)
    report += [
        '从第 2 到第 7 轮，训练 CE 持续降低，固定口径的验证 CE 持续升高，两项验证分量均变差。这个模式与泛化退化相容。训练 CE 同时随 EMA 标签变化，且使用四源混合来训练，不能将二者差值解释为严格同目标泛化差距。',
        '源码设置 Adam 学习率 0.0003，训练循环没有调度器。历史实测梯度范数、每轮 MC/TD 或分支 CE、各分支梯度贡献与除第 2 轮外的参数差均为**数据缺失**。逐轮 CSV 显式标记缺项。',
        '早停和 Gate A 的主参考用同一份原始 10M Target。Gate 在不同的 cal_audit 地图上使用 Cost 排序、超时相关性等不同指标；移动 EMA 参考另列诊断。固定旧参考可以测量相同目标的校准变化，但第 7 轮权重缺失，无法复算晚期排名或改参考后的选模顺序。',
        '', '[训练和早停入口](../stage7_values.py) · [Gate A 判据](../configs/critic_calibration_gate_a.json) · [训练曲线原始记录](../results/fit.json)',
        '', '## 2. Cost 分布与 MAE',
        '',
        '下表是缓存中每条纳入 Stage 7 的转移，其后沿实际行为轨迹计算的有限折扣 Cost。随机和多步前缀早期的有限回报仅描述实际事故分布。它们的训练标签是单步 TD。P0/P1 不计共同接近段。精确零值按数值等于 0 统计。',
    ]
    rows = []
    for s in NAMES:
        for k in names:
            d = cost[s][k]['finite']['distribution']
            event = cost[s][k]['event']
            rows.append([s,k,d['n'],pct(event['nonzero']),pct(d['zero']),pct(d['nonzero']),
                         *[f(d[x]) for x in ('mean','stdev','p50','p75','p90','p95','p99')]])
    add_table(report,('集合','分支','转移数','当步事件','有限回报=0','有限回报≠0','均值','标准差','P50','P75','P90','P95','P99'),rows)
    rows = []
    for s in NAMES:
        for label in ('finite','fixed','moving'):
            blob = cost[s]['all'][label]
            a,b = (blob['groups']['all'][k] for k in ('pre','post'))
            ze,nz = (blob['groups'][k] for k in ('zero','nonzero'))
            rows.append([s,label,pct(blob['distribution']['zero']),
                         *[pair(a[k],b[k]) for k in ('bias','mae','rmse')],
                         pair(ze['pre']['mae'],ze['post']['mae']),pair(nz['pre']['mae'],nz['post']['mae'])])
    add_table(report,('集合','参考','零比例','Bias','MAE','RMSE','真零条件 MAE','真非零条件 MAE'),rows)
    rows = []
    for s in NAMES:
        for label in ('finite','fixed'):
            for key,v in cost[s]['all'][label]['groups'].items():
                if key in ('all','zero','nonzero'):
                    continue
                a,b=v['pre'],v['post']
                rows.append([s,label,key,a['n'],pair(a['bias'],b['bias']),pair(a['mae'],b['mae'])])
    add_table(report,('集合','参考','实际 Cost 区间','条数','Bias','MAE'),rows)
    g = cost['cal_audit']['det']['fixed']
    zero,nonzero,overall = [g['groups'][k] for k in ('zero','nonzero','all')]
    p0 = g['distribution']['zero']
    dz = p0*(zero['post']['mae']-zero['pre']['mae'])
    dn = (1-p0)*(nonzero['post']['mae']-nonzero['pre']['mae'])
    raw = cost['cal_audit']['det']['finite']['groups']
    report += [
        'finite 是实际有限回报，fixed 使用原始冻结 Target，moving 使用第 2 轮 EMA Target。后两者在 MC 样本上只给超时增加尾值，在 TD 样本上使用下一真实潜状态与确定性 Actor。分位区间按各参考的正值 P25/P50/P75/P90 分割，重复边界合并。带符号的 Bootstrap 预测保留原值，负参考单列。各分支前后误差、全部分位区间与预测绝对值 ≤0.1 的比例见 JSON。',
        f"正式 Gate 的 cal_audit/det 固定参考中，平均 Cost 预测 {pair(overall['pre']['prediction_mean'],overall['post']['prediction_mean'])}，真零占 {pct(p0)}。零值条件 MAE {pair(zero['pre']['mae'],zero['post']['mae'])}，非零条件 MAE {pair(nonzero['pre']['mae'],nonzero['post']['mae'])}，分别给总 MAE 变化贡献 {dz:+.3f} 和 {dn:+.3f}，零值帧约占增量的 {pct(dz/(dz+dn))}。",
        f"对同一确定性轨迹只看有限观察，零值条件 MAE {pair(raw['zero']['pre']['mae'],raw['zero']['post']['mae'])}，非零条件 MAE {pair(raw['nonzero']['pre']['mae'],raw['nonzero']['post']['mae'])}，总体 {pair(raw['all']['pre']['mae'],raw['all']['post']['mae'])}。因此稀疏性和贴零预测能解释零值帧与总体 MAE 的一部分差异。正式 Bootstrap 参考下总 MAE 的升高也包含非零样本误差变化，不能全部归因于零值帧。",
        '', '[Cost 分布和条件误差](cost_distributions.json)',
        '', '## 3. 同场景排序、Top-1 与无阈值判别力',
        '',
        '每格给出 pre → post、差值 post − pre 和按场景聚类的 20,000 次配对 Bootstrap 95% CI。Top-1 指按预测 Cost 最小选动作，分数完全相同时对真实 Cost 取均值。K=1 的分组对应各生成器提供的候选，K=3/4/5 同一候选池由三套世界模型交叉评分。排序为场景内计算再等权汇总；AUROC 和 AUPRC 在候选池上计算，重采样整场景。AUPRC 采用 average precision。危险标签用相同的原生事件回报加冻结 Target 超时尾值与原预算比较。',
    ]
    metrics = ('spearman','kendall','top1_regret','top1_true_cost','auroc','auprc')
    rows = []
    for field,models in audit['design_cells'].items():
        for name,m in models.items():
            rows.append([field,name,*[display(m['metrics'][k]) for k in metrics]])
    add_table(report,('K / 口径','模型','Spearman','Kendall τ-b','Top-1 regret','Top-1 真实 Cost','AUROC','AUPRC'),rows)
    rows = []
    for field,models in audit['design_cells'].items():
        for name,m in models.items():
            metrics = m['metrics']
            counts = m['counts']
            rows.append([field,name,display(metrics['mae']),
                         display(metrics['true_state_mae']) if 'true_state_mae' in metrics else '不适用',
                         *(display(metrics[k]) for k in ('false_safe','dangerous_miss','coverage','unsafe_fraction','safe_count','no_safe_in_bank')),
                         f"{counts['pre']['missed']}/{counts['pre']['safe']} → {counts['post']['missed']}/{counts['post']['safe']}",
                         counts['pre']['dangerous']])
    add_table(report,('K / 口径','模型','预测 MAE','真实状态末端 MAE','False-Safe','Dangerous Miss','安全覆盖','预测不安全','每场景可行候选数','候选子集零可行场景率','误判数/安全数','真实危险数'),rows)
    rows = []
    for field,status in audit['P1_minus_P0'].items():
        for version,m in status.items():
            def val(key):
                r = m[key]
                return f"{f(r['delta'])} {interval(r['ci'])}"
            rows.append([field,version,val('spearman'),val('kendall'),val('top1_regret'),val('top1_true_cost')])
    add_table(report,('K / 口径','权重','P1−P0 Spearman','P1−P0 Kendall','P1−P0 regret','P1−P0 Top-1 真实 Cost'),rows)
    report += [
        '全部 K×模型序列评分的 AUROC 点估计下降，全部差值区间覆盖零。Spearman、Kendall 与 AUPRC 没有跨时域稳定改善。Top-1 真实 Cost 没有一致下降。K=3 的 P0 序列排序变弱，Top-1 真实 Cost 的点估计上升。置信区间按各指标单独计算。',
        'P1 相对 P0 的 Spearman 和 Top-1 regret 没有跨时域稳定优势。K=1 的两组候选由不同生成器提出，该对比包含候选组成差异。K≥3 共用候选池，可直接衡量评分差别。K=1 没有独立想象末端值。原始缓存未记录完整 AP/ADM 通过或实际规划回退，候选子集零可行数仅是离线统计。',
        '', '[逐指标点估计与区间 CSV](candidate_diagnostics.csv) · [完整配对统计 JSON](candidate_diagnostics.json)',
        '', '## 4. 安全覆盖率与危险漏报',
        '',
        f"P1 的 K=3 末端安全覆盖 {pct(p1['coverage']['pre'])} → {pct(p1['coverage']['post'])}，Dangerous Miss {pct(p1['dangerous_miss']['pre'])} → {pct(p1['dangerous_miss']['post'])}，漏报候选由 111/150 变为 38/150。",
        f"恢复同样 {pct(p1['coverage']['pre'])} 的覆盖率时，校准后排序漏报 {pct(decomposition['post_ranking_pre_coverage']['value'])}。只把原排序覆盖收缩到 {pct(p1['coverage']['post'])} 时，漏报为 {pct(decomposition['pre_ranking_post_coverage']['value'])}。",
        f"以两种交换顺序平均分解，漏报净下降 {matched_pct(decomposition['total_reduction'])}，覆盖收缩贡献 {matched_pct(decomposition['coverage_component'])}，排序变化贡献 {matched_pct(decomposition['ranking_component'])}。界点同分数按比例分配。每个场景重采样内重新匹配覆盖率。这是现有候选库上的阈值分解，没有执行重新规划或驾驶。",
        '', '## 5. EMA Target 滞后',
        '',
        '原 10M 模型状态包含两套 Target。Stage 7 经原加载入口恢复完整 model state_dict。tau=0.01 的 Q 和 C Polyak 更新各在每个 Adam minibatch 的 optimizer.step 后执行一次，下一 minibatch 用更新后的 Target 构造标签。1,818 次更新每轮，既非每轮一次，也无额外独立的 Target 步。固定在线参数时理论 EMA 半衰期约 69 次更新。',
    ]
    rows = []
    for label in ('initial_10m','epoch_2'):
        for name,m in gaps[label].items():
            rows.append([label,name,f(m['l2'],6),pct(m['relative_l2']),f(m['rms'],6),f(m['max_abs'],6)])
    add_table(report,('权重','网络','绝对 L2','相对 L2','参数 RMS','最大绝对差'),rows)
    rows = []
    for s in NAMES:
        r = cost[s]['fixed_to_moving_target']['det']
        ce = cost[s]['det']['cross_entropy']
        ranks = cost[s]['det_ranks']
        rows.append([s,r['n'],f(r['mean'][1]),f(r['mean_abs'][1]),
                     f(sum(ce['post_fixed_CE']),5),f(sum(ce['post_moving_CE']),5),
                     pair(ranks['post_fixed']['all'][1],ranks['post_moving']['all'][1])])
    add_table(report,('集合','det 超时样本','移动−固定 Cost 目标均值','平均绝对变化','第2轮对固定标签 CE','第2轮对移动标签 CE','第2轮 Cost Spearman 固定→移动'),rows)
    rel = cost['cache_reproduction']
    report.append(f"CPU 只读前向按场景、分支与时间步对齐全部 {cost['cal_audit']['all']['fixed']['distribution']['n']:,} 条正式缓存。Cost 预测相对于落盘原始分数的平均绝对差为 pre {rel['pre']['mae'][1]:.2e}、post {rel['post']['mae'][1]:.2e}。候选评估直接使用已落盘分数。")
    report += [
        '本轮证实固定原 Target 与第 2 轮移动 Target 的监督值有差异，也证实早停对两种参考的数值敏感。移动 Target 由同一校准过程得出，置换后得分改善不能独立验证真实价值。在线与同阶段 EMA 的两个可观察间距均未扩大。缺少第 1、3–7 轮 Target 和在线存档，无法确认训练途中是否短暂出现异常滞后，更无法将 Gate 失败归因于 EMA。',
        '', '[两套 Target 参数差](target_parameter_gaps.json) · [Target 更新顺序](../stage7_values.py#L140)',
        '', '## 6. 监督语义与训练贡献',
        '',
        '原生缓存的逐步事件代价为碰撞或出界指示量。折扣 γ_R=0.95，γ_C=0.997。det 与 MPPI 最后一步前缀及确定性接管段用 MC，超时接真末观测的 Target。random 与 MPPI 非末步用实际一步信号加下一真实潜状态的确定性 Actor Target。真实终止令尾值为零。Reward Target 保留原生随机两头取最小，Cost Target 先逐头解码再取五头均值。固定参考对 Reward 的十种两头最小值取确定性期望。',
    ]
    rows = []
    for s in NAMES:
        counts=cost[s]['counts']
        total=sum(counts.values())
        rows.append([s,*[f"{counts[str(k)]:,} ({pct(counts[str(k)]/total)})" for k in range(5)]])
    add_table(report,('集合','det MC','random TD','MPPI 非末步 TD','MPPI 末步 MC','MPPI 接管 MC'),rows)
    rows = []
    for name in (*SOURCE,'MC','TD'):
        d = cost['cal_train'][name]
        q,c = d['cross_entropy']['post_fixed_CE']
        sq,sc = d['fixed_post_share_of_CE']
        rows.append([name,f(q),f(c),pct(sq),pct(sc)])
    add_table(report,('训练集分支或标签','第2轮固定参考 Q CE','第2轮固定参考 C CE','Q CE 总量占比','C CE 总量占比'),rows)
    report += [
        '完整 randperm 每轮遍历全部转移，不按分支或结局重加权。上述 CE 是将第 2 轮落盘权重在同一个旧参考下离线重评分得到。历史批次实际梯度、优化冲突及分支损失贡献均为数据缺失。MC 与 TD 在理想固定点共享确定性 Qπ；现有数据只证实二者实际标签来源、尺度和状态分布不同，无法验证同一状态动作上的目标冲突。',
        '已证实的指标错位是按 det 全帧 Q+C CE 选模，Gate 则用 Cost 排序、超时相关性和 Bias 的阈值，Planner Audit 还要求同场景候选排序。历史 Gate 未通过的三项为全帧超时 Cost Pearson 0.4891、全帧 Cost Spearman 0.4779、H=3 Cost Spearman 0.4893，门槛均为 0.50。',
        '', '## 7. 冻结 Encoder 的证据与缺口',
        '',
    ]
    gl = gate['gate_cohorts']
    pre = gl['pre']['real']['common_G_boot_or_natural']['cost']['spearman']
    post = gl['post']['real']['common_G_boot_or_natural']['cost']['spearman']
    report += [
        f"同一个冻结 Encoder 上重新校准 Critic，det 的固定参考 Cost Spearman 从 {f(pre)} 提高到 {f(post)}。这表明冻结特征仍能支持一部分排序改善。真实末端状态直接编码后 K=3 的 Cost MAE 也升高，所以想象末端误差无法单独解释当前劣化。",
        '当前缓存含冻结 latent 与既有两版权重，缺少同训练预算的另一种表征、相同输入和固定参考的收敛控制、晚期检查点，以及按场景比较原始观测可分性的直接数据。无法确认冻结 StructuredStateEncoder 的表征上限，也无法区分 Critic 容量和选模目标失配的相对贡献。',
        '', '## 8. 最小后续验证',
        '',
        '在新实验中保持冻结表征、同批四源数据、原始算法与训练调度。记录每轮在线和 EMA Critic，并在一份固定独立验证集上同时用固定参考、同轮 EMA 参考和完整自然终止回报评分。并列比较原有 CE 选择与预先冻结的 Cost 排序和超时校准选择。保留 per-source 与 MC/TD 的实际 minibatch 损失和梯度统计，才能检验训练不足和误早停。只在上述对照排除监督与选模解释后，才需要表征对照。',
        '',
        'C. 现有证据不足，需要进一步定位',
    ]
    (OUT/'REPORT_STAGE7_FAILURE_DIAGNOSIS.md').write_text('\n'.join(report)+'\n')


if __name__=='__main__':
    main()
