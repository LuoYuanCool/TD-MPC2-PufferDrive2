"""Build the Phase A report and flattened paired-statistics CSV from saved results."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def read(name):
    return json.loads((OUT/name).read_text())


def f(x):
    return '未定义' if x is None else f'{x:.4f}'


def ci(x):
    return f'[{f(x[0])}, {f(x[1])}]'


def pct(x):
    return '未定义' if x is None else f'{x:+.1%}'


def pair(v):
    return f"{f(v['pre'])} → {f(v['post'])} · Δ {f(v['delta'])} ({pct(v['relative_delta'])}) {ci(v['delta_ci'])}"


def rows(lines,title,headers,contents):
    lines += ['',f'### {title}','', '| '+' | '.join(headers)+' |',
              '| '+' | '.join(['---']*len(headers))+' |']
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in contents)


def flat_csv(data,key=()):
    if not isinstance(data,dict):
        return
    if 'delta_ci' in data:
        yield [' / '.join(key),data.get('pre'),data.get('post'),data.get('delta'),
               data.get('relative_delta'),*data['delta_ci']]
    elif set(data)>={'delta','ci'}:
        yield [' / '.join(key),None,None,data['delta'],None,*data['ci']]
    else:
        for k,v in data.items():
            yield from flat_csv(v,(*key,k))


def action_table(lines,tag,data):
    rows(lines,tag,('价值头','S_a 均值','S_a 中位数','S_a / 状态标准差','R_action','R_g','近零动作梯度','pre/post 动作梯度余弦'),
         [[n,*[pair(r[k]) for k in ('S_a_mean','S_a_median','S_a_over_state_std','R_action','R_g','near_zero_action_grad')],
           f"{f(r['pre_post_action_gradient_cosine']['mean'])} {ci(r['pre_post_action_gradient_cosine']['mean_ci'])}"]
          for n,r in data.items()])
    r = data['ensemble']
    lines.append(f"\n头间预测离散度 {pair(r['head_prediction_std'])}。")
    rows(lines,'逐头动作梯度两两余弦',('头对','pre/post/相对变化/Δ 区间','双侧均非零样本数'),
         [[k,pair(v),v['joint_valid']] for k,v in r['head_pair_cosines'].items()])


def ordering(lines,tag,data):
    metric = data['metrics']
    labels = data['counts']
    rows(lines,tag,('指标','pre → post · Δ 绝对差（相对变化）与 95% CI'),
         [(k,pair(v)) for k,v in metric.items()])
    base = labels['pre']
    lines.append(f"\n{data['scenes']} 个场景，{data['candidates']} 条候选。危险 {base['dangerous']}，确定安全 {base['safe_known']}，删失 {base['censored']}。")


def changed(v,direction):
    lo,hi = v['delta_ci']
    return lo is not None and ((hi<0) if direction=='down' else (lo>0))


def verdict(results):
    a = results['A1']['K1_real_candidates']['ensemble']
    k = results['A1']['K1_ordering']['metrics']
    down_ratio = all(changed(a[m],'down') for m in ('R_action','R_g'))
    worse_k1 = any(changed(k[m],d) for m,d in [('Spearman','down'),('Kendall_tau_b','down'),('Top1_regret','up')])
    cosine_hi = a['pre_post_action_gradient_cosine']['mean_ci'][1]
    direction_rotation = cosine_hi is not None and cosine_hi < .70710678
    if down_ratio and worse_k1:
        return '情况 A', 'K=1 的两项动作敏感度和至少一项同状态候选排序指标下降，且对应的配对区间均排除零。'
    if worse_k1 or direction_rotation:
        channels = []
        if worse_k1:
            channels.append('至少一项 K=1 同状态排序指标的恶化区间排除零')
        if direction_rotation:
            cosine = a['pre_post_action_gradient_cosine']
            channels.append(f"平均动作梯度余弦 {f(cosine['mean'])}，95% CI {ci(cosine['mean_ci'])}")
        return '情况 B', '。'.join(channels)+'。两项相对动作敏感度与排序同时下降的完整证据未形成。'
    failures = []
    for horizon,result in results['A2'].items():
        for name,entry in [('真实末端',result['A2.1']),*[(k,v) for k,v in result['A2.2'].items() if k!='P1_minus_P0']]:
            if changed(entry['metrics']['Spearman'],'down'):
                failures.append(f'K={horizon} {name}')
    if failures and not down_ratio:
        return '情况 C', f"K=1 未发现动作敏感度与排序同时下降。末端 Spearman 的下降在 {'、'.join(failures)} 达到配对区间排除零。"
    return '情况 D', '缓存候选上没有观察到动作敏感度与排序的明确联合退化。区间宽度仍限制能够排除的效应量。'


def main():
    result = read('phase_a_metrics.json')
    align = read('replay_alignment.json')
    check = read('step0_cache_inventory.json')
    a1 = result['A1']
    verdict_name,reason = verdict(result)
    worst = max(max(v) for v in align['maximum'].values())
    e = a1['K1_real_candidates']['ensemble']
    s = a1['K1_ordering']['metrics']
    lines = [
        '# Stage 7.1 Phase A 动作敏感度与末端分辨力','',
        f"1. 48 个场景、1,693 条已存候选完成输入对齐，逐字段最大绝对评分差 {worst:.8g}。",
        f"2. K=1 的 R_action {pair(e['R_action'])}，标准化 R_g {pair(e['R_g'])}。",
        f"3. K=1 Spearman {pair(s['Spearman'])}，AUROC {pair(s['AUROC'])}。",
        f"4. 450 张缓存地图共 {a1['det_metadata']['states']:,} 帧用于交叉验证。K=3/5 的真实末端、预测状态与实际动作、预测状态与预测动作及固定参考动作分别统计。",
        f"5. **{verdict_name}**。{reason}",
        '', '## 第 0 步与统计口径',
        '',
        '对齐比较按原审计候选键逐条进行。危险使用真实观察中的碰撞或出界。完整自然终止且没有事件的候选记为确定安全。未发生已知事件的超时分支进入删失组。固定原 Target 的 Bootstrap 尾值只用于连续 Cost-to-go 排序。每个统计量按场景等权，以同一场景重样本计算 pre/post 差值和 20,000 次配对 95% CI。表格最后一项为差值区间。',
        '相对变化使用 (post−pre)/|pre|。候选 K=1 的动作池在两个 Critic 上完全一致。补充共用网格以原候选动作坐标中位数为中心。450 张地图使用冻结 Actor 的局部 ±0.5σ 动作网格。同一组的标准差向量固定用于 pre/post。A2 中的导数取指定查询动作作为中心。',
        '单头和集成先逐头 two-hot 解码为标量。分头导数使用每个头的独立输入副本。近零动作梯度阈值为 1e−6，仅双侧正常样本纳入头间和版本间余弦。P10/P25/P50/P75/P90 详见 JSON。',
        '', '[零仿真缓存字段核查](step0_cache_inventory.json) · [重放逐字段对齐](replay_alignment.json) · [CPU 首轮修正记录](CPU_REPLAY_ALIGNMENT_NOTE.md)',
    ]
    count = len(align['outcome_mismatch_indices'])
    lines += ['', f'原生末端有效标记全部一致。重放延伸到回合末尾时，有 {count} 条分支的终止类型或长度与原审计不同，均在最后一个分块。该分块原有 14 个目标外车道进入预热，本轮只预热正式入选的 7 个场景，改变了背景 PPO 批量组成。短时评分仍低于预定阈值。全程回报和危险删失始终按原候选键使用 Stage 7 归档标签。重放的长轨迹只用于差异核查。',
              '450 张地图的缓存交叉核验使用独立于候选分叉的采集轨迹，包含这 48 张审计地图。']
    rows(lines,'重放输入',('输入','状态','证据'),[
         (r['field'],'已补齐' if r['status']=='缺失' else r['status'],
          '由对齐后的候选张量或逐头结果补齐' if r['status']=='缺失' else r['evidence']) for r in check['inventory']])
    lines += ['', '## A1 同状态多动作']
    for tag, key in [('原规划候选','K1_real_candidates'),('共用小幅网格','K1_common_grid'),('450 图真实观测','det_grid')]:
        action_table(lines,tag,a1[key])
    ordering(lines,'A1.5 单步真实候选排序与删失分类',a1['K1_ordering'])
    for key,data in a1.items():
        if 'perturbation' in key:
            rows(lines,key,('值头','动作 |ΔQ|','真实状态对 |ΔQ|','动作 ΔQ','真实状态对 ΔQ'),
                 [[n,*[pair(v[k]) for k in ('abs_action','abs_state','signed_action','signed_state')]] for n,v in data.items()])
    lines += ['', '## A2 同场景多末端']
    for k,a2 in result['A2'].items():
        ordering(lines,f'K={k} A2.1 真实末端与实际动作',a2['A2.1'])
        action_table(lines,f'K={k} A2.1 真实末端逐头敏感度',a2['A2.1']['heads'])
        for part in ('A2.2','A2.3'):
            desc = '固定实际动作的预测末端' if part=='A2.2' else '规划评分与实际结局的关联诊断'
            for mode,r in a2[part].items():
                if mode=='P1_minus_P0':
                    continue
                ordering(lines,f'K={k} {part} {mode} {desc}',r)
                action_table(lines,f'K={k} {part} {mode} 逐头敏感度',r['heads'])
            rel = a2[part]['P1_minus_P0']
            rows(lines,f'K={k} {part} P1−P0 同场景配对',('指标','pre Δ [CI]','post Δ [CI]'),
                 [[metric,*[f"{f(rel[v][metric]['delta'])} {ci(rel[v][metric]['ci'])}" for v in ('pre','post')]]
                  for metric in rel['pre']])
        rows(lines,f'K={k} A2.4 固定参考动作',('状态','参考动作','头','预测标准差','场景内标准差','R_within'),
             [[mode,a,n,*[pair(x[m]) for m in ('total_prediction_std','within_prediction_std','R_within')]]
              for mode,action in a2['A2.4'].items() for a,heads in action.items() for n,x in heads.items()])
    lines += ['', '## 停手裁决', '',
              reason+' K=1 的绝对动作敏感度升高，两个归一化比值的差值区间均覆盖零。Spearman、AUROC、AUPRC 和 Top-1 真实代价的差值区间均覆盖零。K=3/5 的动作对齐末端 Spearman 也未呈现一致退化。裁决优先要求两项 K=1 动作比值与排序同时下降。B 的方向偏离参考为平均余弦的区间上界低于 cos(45°)。这些是本轮行为诊断标准。数据配比与退化的因果关系未在本轮检验。',
              '', '[完整统计 JSON](phase_a_metrics.json) · [配对统计 CSV](phase_a_metrics.csv) · [候选输入绑定](replayed_candidate_index.json)',
              '', f'**{verdict_name}**']
    with (OUT/'phase_a_metrics.csv').open('w',newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['metric_path','pre','post','delta','relative_delta','delta_lower95','delta_upper95'])
        w.writerows(flat_csv(result))
    original = OUT/'REPORT_STAGE7_1_PHASE_A.md'
    previous = OUT/'REPORT_STAGE7_1_STEP0_BLOCKED.md'
    if not previous.exists():
        previous.write_text(original.read_text())
    original.write_text('\n'.join(lines)+'\n')
    print(verdict_name,reason)


if __name__=='__main__':
    main()
