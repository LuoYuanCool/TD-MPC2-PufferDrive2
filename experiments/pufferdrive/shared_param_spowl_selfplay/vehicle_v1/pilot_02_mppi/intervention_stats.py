"""CPU aggregation of frozen single-action interventions. No interaction with training."""
import csv
import hashlib
import json
import os
import itertools
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
LEADS=(5,3,10,2,0)
SOURCES=('B','D','BD','DB','R','S','S_best','S_mean')
RANKS=(
    ('immediate','one',-1),('window','three',-1),('tail','later',-1),('jp','incident',-1),
    ('task_offroad','offroad',-1),('task_collision','collision',-1),
    ('jp','safe',-1),('jr','safe',1),('s_score','safe',1))
CALIBRATION=RANKS[:6]
N_BOOT=20000


def save(path,content):
    """Atomic create and idempotent reuse of the same report. Never overwrite."""
    if path.exists():
        if path.read_bytes()!=content.encode():
            raise RuntimeError(f'Different result exists at {path}')
        return
    tmp=path.with_suffix(path.suffix+f'.partial_{os.getpid()}')
    tmp.write_text(content)
    tmp.rename(path)


def write(path,rows):
    from io import StringIO
    s=StringIO()
    rows=list(rows)
    w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
    save(path,s.getvalue())


def truth(a, target):
    return int({'one':a['event_1']>0,'three':a['event_3']>0,'incident':a['event_end']>0,
                'offroad':a['event_end']==2,'collision':a['event_end']==1,
                'later':a['event_end']>0 and a['event_3']==0,'safe':a['outcome_end']=='safe'}[target])


def mechanism(meta,rows,plan):
    """One vehicle, one decision. Outcomes are observed on its unique first actions only."""
    mapped={k:a for a in rows for k in a['sources'].split('|')}
    assert set(mapped)==set(SOURCES) and len({(a['accel'],a['steer']) for a in rows})==len(rows)
    orig=mapped[meta['source']]
    assert orig['candidate']==0
    case=meta['sample']=='case'
    if case:
        assert orig['event_end']==2 and orig['first_tick']==meta['t']
        assert (orig['event_3']>0)==(meta['lead']<=2)
    if meta['sample']=='control':
        assert orig['outcome_end']=='safe'
    good=[r for r in rows if truth(r,'safe')]
    better=[r for r in good if r['s_score']>orig['s_score']]
    safer=[r for r in good if r['jp']<orig['jp']]
    if not case:
        label='control'
    elif not good:
        label='no_safe_candidate'
    elif better:
        label='higher_S_success'
    elif safer:
        label='lower_JP_but_return_loss'
    elif all(a['jp']>orig['jp'] for a in good):
        label='JP_inversion'
    else:
        label='tie_unclear'
    b=mapped['S_best']
    s=mapped['S']
    avg=mapped['S_mean']
    top=max(rows,key=lambda a:a['s_score'])
    actor_opportunity=any(a['jp']<orig['jp'] and a['s_score']>orig['s_score'] for a in good)
    discarded=plan['best_score']>plan['s_score'] and b['candidate']!=s['candidate']
    missed=discarded and truth(b,'safe') and not truth(s,'safe')
    s_changed=s['candidate']!=orig['candidate']
    return dict(**meta,n_unique=len(rows),n_safe=len(good),n_incident=sum(truth(r,'incident') for r in rows),
                n_3step_incident=sum(truth(r,'three') for r in rows),class_name=label,
                lower_JP_success=bool(safer),higher_S_success=bool(better),
                lower_JP_and_higher_S_success=actor_opportunity,top_S_first_success=truth(top,'safe'),
                S_fallback=not plan['accept'],S_action_changed=s_changed,
                S_discarded_higher_sequence=discarded,
                S_discarded_first_beats_chosen=discarded and b['s_score']>s['s_score'],
                S_discarded_success=bool(missed),
                S_mix_lost_success=bool(missed and plan['accept']),
                S_fallback_lost_success=bool(missed and not plan['accept']),
                S_mean_better_but_fallback=not plan['accept'] and truth(avg,'safe') and not truth(s,'safe'),
                S_recovered=bool(case and truth(s,'safe')),S_damaged=bool(not case and truth(s,'incident')),
                S_delayed_off=bool(case and s['off_tick']>meta['t']))


def per_vehicle(meta,rows,table):
    for pred,y,sign in RANKS:
        scores=[]
        for a,b in itertools.combinations(rows,2):
            d=truth(a,y)-truth(b,y)
            if d:
                scores.append(np.sign(d*(a[pred]-b[pred])*sign))
        table['ranking_per_vehicle'].append(dict(**meta,prediction=pred,outcome=y,pairs=len(scores),
                   excluded_equal_truth=len(rows)*(len(rows)-1)//2-len(scores),
                   correct=scores.count(1),wrong=scores.count(-1),ties=scores.count(0),
                   fraction=scores.count(1)/len(scores) if scores else None))
    for pred,y,_ in CALIBRATION:
        real=np.array([truth(a,y) for a in rows])
        p=np.array([a[pred] for a in rows])
        table['calibration_per_vehicle'].append(dict(**meta,prediction=pred,outcome=y,
                n=len(rows),p=p.mean(),observed=real.mean(),bias=(p-real).mean(),brier=((p-real)**2).mean()))


def transitions(meta,rows,table):
    amap={k:a for a in rows for k in a['sources'].split('|')}
    base=amap[meta['source']]
    assert len(amap)==8
    for k in SOURCES:
        a=amap[k]
        table['source_map'].append(dict(**meta,origin=k,candidate=a['candidate']))
        table['response_per_vehicle'].append(dict(**meta,origin=k,candidate=a['candidate'],
             changed=a['candidate']!=base['candidate'],
             max_abs_action_delta=max(abs(a[c]-base[c]) for c in ('accel','steer')),
             accident_3=truth(a,'three'),accident_10=int(a['event_10']>0),
             accident_to_success=int(truth(base,'incident') and truth(a,'safe')),
             success_to_accident=int(truth(base,'safe') and truth(a,'incident')),
             delayed_off=int(base['off_tick']>=0 and a['off_tick']>base['off_tick']),
             first_off_delayed=int(base['event_end']==2 and a['event_end']==2 and a['first_tick']>meta['t']),
             to_collision=truth(a,'collision'),to_offroad=truth(a,'offroad'),
             to_timeout=int(a['outcome_end']=='timeout'),to_safe=truth(a,'safe'),
             d_safe=truth(a,'safe')-truth(base,'safe'),d_incident=truth(a,'incident')-truth(base,'incident'),
             d_timeout=int(a['outcome_end']=='timeout')-int(base['outcome_end']=='timeout'),
             d_jp=a['jp']-base['jp'],d_jr=a['jr']-base['jr'],d_s=a['s_score']-base['s_score']))


def collect(root):
    table=defaultdict(list)
    cost=Counter()
    for group in ('B','D'):
        f=root/group
        selection=json.loads((f/'selection.json').read_text())
        table['eligible'].extend(selection['losses'])
        selected=selection['selected']
        assert len(selected)==2*sum(x['status']=='eligible' for x in selection['losses'])
        matches={(x['pair'],x['sample']):x for x in selected}
        for x in selected:
            if x['sample']!='case':
                continue
            y=matches[x['pair'],'control']
            table['matches'].append(dict(source=group,pair=x['pair'],**{i+'_'+k:r[k]
              for i,r in [('case',x),('control',y)] for k in ('scenario_id','track_id','t','start','curvature')},
              abs_dist=abs(x['start']-y['start']),abs_curve=abs(x['curvature']-y['curvature']),
              abs_tick=abs(x['t']-y['t']),same_band=(x['start']>=100)==(y['start']>=100)))
        state_count=0
        for p in sorted(f.glob('part_*.json')):
            data=json.loads(p.read_text())
            cost.update(data['cost'])
            costs={'source':group,'file':p.name,**data['cost']}
            table['cost'].append(costs)
            table['states'].extend(data['states'])
            state_count+=len(data['states'])
            valid={x['state']:x for x in data['states'] if x['status']=='verified'}
            byid=defaultdict(list)
            for a in data['actions']:
                byid[a['state']].append(a)
            assert set(valid)==set(byid)
            plans={(x['state'],x['mode']):x for x in data['plans']}
            for sid,x in valid.items():
                meta={k:x[k] for k in ('state','source','sample','pair','scenario_id','track_id','t','lead','tick')}
                entries=byid[sid]
                table['mechanism'].append(mechanism(meta,entries,plans[sid,'S']))
                per_vehicle(meta,entries,table)
                transitions(meta,entries,table)
                table['actions'].extend({**meta,**a} for a in entries)
            for sub in ('plans','sequences'):
                table[sub].extend({**valid[a['state']],**a} for a in data[sub])
        assert state_count==len(selected)*5
    return table,cost


def grouped(rows,keys):
    buckets=defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in keys)].append(r)
    for k,v in buckets.items():
        yield dict(zip(keys,k)),v


def vehicle_key(a):
    return a['source'],a['sample'],a['scenario_id'],a['track_id']


def reduce_table(table):
    grouping=('source','sample','lead')
    verified=Counter(vehicle_key(r) for r in table['states'] if r['status']=='verified')
    common={k for k,v in verified.items() if v==len(LEADS)}
    for key,rows in grouped(table['states'],grouping):
        table['eligibility'].append(dict(**key,n=len(rows),usable=sum(x['status']=='verified' for x in rows),
            short=sum(x['status']=='history_short' for x in rows),
            other_unusable=sum(x['status'] not in ('verified','history_short') for x in rows),
            common=sum(vehicle_key(x) in common for x in rows)))
    for cohort in ('all','common'):
        def current(name):
            return [x for x in table[name] if cohort=='all' or vehicle_key(x) in common]
        for key,rows in grouped(current('ranking_per_vehicle'),(*grouping,'prediction','outcome')):
            f=[r['fraction'] for r in rows if r['pairs']]
            table['ranking_summary'].append(dict(**key,cohort=cohort,n_cars=len(rows),comparable_cars=len(f),
                 mean_correct=np.mean(f) if f else None,
                 **{k:sum(r[k] for r in rows) for k in ('pairs','correct','wrong','ties','excluded_equal_truth')}))
        for key,rows in grouped(current('calibration_per_vehicle'),(*grouping,'prediction','outcome')):
            table['conditional_calibration'].append(dict(**key,cohort=cohort,n_cars=len(rows),
                 unique_actions=sum(r['n'] for r in rows),
                 **{k:np.mean([r[k] for r in rows]) for k in ('p','observed','bias','brier')}))
        for key,rows in grouped(current('response_per_vehicle'),(*grouping,'origin')):
            table['transfers'].append(dict(**key,cohort=cohort,n=len(rows),
                  **{k:sum(r[k] for r in rows) for k in ('changed','accident_3','accident_10','accident_to_success',
                       'success_to_accident','delayed_off','first_off_delayed','to_collision','to_offroad',
                       'to_timeout','to_safe','d_safe','d_incident','d_timeout')},
                  **{k:np.mean([r[k] for r in rows]) for k in ('d_jp','d_jr','d_s')}))
        for key,rows in grouped(current('mechanism'),grouping):
            counts=Counter(x['class_name'] for x in rows)
            table['classification'].append(dict(**key,cohort=cohort,n=len(rows),unique=sum(x['n_unique'] for x in rows),
                 possible=sum(x['n_safe']>0 for x in rows),**{k:counts[k] for k in (
                     'no_safe_candidate','higher_S_success','lower_JP_but_return_loss','JP_inversion','tie_unclear')},
                 **{k:sum(r[k] for r in rows) for k in ('lower_JP_success','lower_JP_and_higher_S_success',
                     'S_fallback','S_discarded_higher_sequence','S_discarded_success','S_mix_lost_success',
                     'S_fallback_lost_success','S_mean_better_but_fallback','S_recovered','S_damaged',
                     'S_delayed_off','top_S_first_success')}))


def bootstrap(table):
    """Matched differences at the main early intervention lead only, by whole scenario."""
    select=[r for r in table['response_per_vehicle'] if r['lead']==5]
    for key,rows in grouped(select,('source','sample')):
        scene=sorted(set(r['scenario_id'] for r in rows))
        metrics=('d_safe','d_incident','d_timeout')
        totals=np.zeros((len(scene),len(SOURCES),len(metrics)+1))
        for r in rows:
            totals[scene.index(r['scenario_id']),SOURCES.index(r['origin'])]+=[1,*[r[k] for k in metrics]]
        draws=np.random.default_rng(20261119).integers(len(scene),size=(N_BOOT,len(scene)),dtype=np.int32)
        counts=np.zeros((N_BOOT,len(scene)),np.int16)
        np.add.at(counts,(np.arange(N_BOOT)[:,None],draws),1)
        samples=(counts @ totals.reshape(len(scene),-1)).reshape(N_BOOT,len(SOURCES),-1)
        for i,origin in enumerate(SOURCES):
            for j,metric in enumerate(metrics,1):
                vals=samples[:,i,j]/samples[:,i,0]
                lo,hi=np.quantile(vals,[.025,.975])
                table['paired_t5'].append(dict(**key,origin=origin,metric=metric,n_maps=len(scene),
                  n_cars=int(totals[:,i,0].sum()),net_count=int(totals[:,i,j].sum()),
                  diff_pp=100*totals[:,i,j].sum()/totals[:,i,0].sum(),lo_pp=100*lo,hi_pp=100*hi))


def fmt(v,precision=3):
    if v is None:
        return '—'
    if isinstance(v,int):
        return str(v)
    return f'{v:.{precision}f}'


def append_table(lines,columns,rows):
    lines+=['','|'+'|'.join(columns.split())+'|','|'+'---|'*len(columns.split())]
    lines.extend('|'+'|'.join(map(str,row))+'|' for row in rows)
    lines.append('')


def pick(rows,**criteria):
    return [r for r in rows if all(r[k]==v for k,v in criteria.items())]


def report(root,table,cost):
    d=str(root.relative_to(ROOT))
    lines=['# 固定集首事故前一步动作干预 · Seed 1','',
           'B、D 各用 300K 权重作来源。只解释按出界筛选的条件样本和匹配的正常到达对照。'
           '所有真实分支只替换首个动作，不能将其结果解释成连续重规划的闭环成绩。',
           '',f'配置、输入标识及标签短测见 [identity.json]({d}/identity.json)。'
           f'逐车筛选见 [eligible.csv]({d}/eligible.csv)，逐起点复现状态见 [states.csv]({d}/states.csv)。',
           '', '## 筛选与配对','']
    for g in ('B','D'):
        a=pick(table['eligible'],source=g)
        b=pick(a,status='eligible')
        p=pick(table['matches'],source=g)
        lines.append(f"- {g} 侧独有曾出界 {len(a)} 辆，排除先碰撞 {len(a)-len(b)} 辆，"
                     f"首事故出界 {len(b)} 辆，另匹配 {len(p)} 辆。"
                     f"同一动作时钟 {sum(r['abs_tick']==0 for r in p)} 对，同一距离段 {sum(r['same_band'] for r in p)} 对。"
                     f"初距、曲率绝对差中位数为 {np.median([r['abs_dist'] for r in p]):.2f} m、"
                     f"{np.median([r['abs_curve'] for r in p]):.4f} /m。")
    lines+=['', '按首事故动作 t 由晚到早贪心无放回匹配。对照的伪 t 优先同剩余时间，其次同 ≥100 m 分层，'
          '再最小化 log(1+初距) 与 log(1+100×曲率) 的绝对差之和。'
          '曲率取 t−5 决策前的道路前瞻值，历史不足用首帧，未识别车道与直线均记 0。'
          f'匹配误差见 [matches.csv]({d}/matches.csv)。'
          '车型、时钟或轨迹选择可能仍带来差异，匹配只辅助解释。']
    append_table(lines,'来源 样本 t−5 t−3 t−10 t−2 t 五点共有效 历史不足起点 复现失败起点',[
        [g,'出界' if z=='case' else '到达对照',*[next(x['usable'] for x in rows if x['lead']==lead) for lead in LEADS],
         rows[0]['common'],sum(x['short'] for x in rows),sum(x['other_unusable'] for x in rows)]
        for g,z in itertools.product(('B','D'),('case','control'))
        for rows in [pick(table['eligibility'],source=g,sample=z)]])
    lines+=['动作编号从 0 起，t 指执行后首次触发原生出界的动作。恢复实际执行前的原生实体、观测、DDR 历史、'
           '生命周期、槽位、时钟和随机状态。原始 16 图批次重建时逐值复核 Actor 全车动作，'
           '分支恢复后需逐步复现原始全车观测、目标动作、首事故、事件序列、到达和首生结束帧。'
           '同一模型对逐值相同的输入复用确定性前向值，有任一观测值变化即重新推理，其他车始终闭环响应。'
           '各车不跨首生。','',
           '## 提前干预与短期风险','',
           'Classic 归一化动作顺序为纵向、转向，原生缩放为 4 m/s² 和 1 rad。BD 用 B 纵向、D 转向，DB 反之。'
           'R、S 为各自真实规划返回的首动作。S_best 为两轮最佳已采样，S_mean 为最终精英加权均值。'
           '同一状态逐值相同的动作只分支一次，以下按各来源映射展示，横行不可求和。']
    for g in ('B','D'):
        lines+=['',f'### {g} 来源，主分析 t−5']
        append_table(lines, '首动作 出界样本数 改动作 3步事故 10步事故 事故转成功 仍首出界 其中延迟 转碰撞 转无事故超时 对照数 对照转事故 对照转超时',[
            [o,case['n'],case['changed'],case['accident_3'],case['accident_10'],case['accident_to_success'],
             case['to_offroad'],case['first_off_delayed'],case['to_collision'],case['to_timeout'],
             control['n'],control['success_to_accident'],control['to_timeout']]
            for o in SOURCES
            for case in pick(table['transfers'],source=g,lead=5,origin=o,cohort='all',sample='case')
            for control in pick(table['transfers'],source=g,lead=5,origin=o,cohort='all',sample='control')])
    lines+=[f'其余起点和五点共同有效子集见 [transfers.csv]({d}/transfers.csv)。'
            f'主起点同一来源、样本内按场景配对 20,000 次区间见 [paired_t5.csv]({d}/paired_t5.csv)。'
            '估计受筛选和小分母限制。t−5、t−3、t−10 的原轨迹三步内没有这次事故，不能用这几个起点判定窗口漏报。'
            't−2 的三步覆盖该事故，t 单独看即时读出。','',
            '## 风险排序与条件校准','',
            '所有首动作均按来源 Actor 预测后两步，计即时风险、三步首次事故风险、加权尾值及其和 JP。'
            'JR 与 S 分用同一续跑口径。93 类任务头经真实标签函数及掩码核对，成功类 0–89，首次碰撞 90、出界 91、无事故超时 92。'
            '首次事故动作仍受监督，同帧到达与事故计事故。按任务头类别分开判断碰撞和出界。JP 对照任意首事故。']
    def rank_cell(rows,pred,target):
        matches=pick(rows,prediction=pred,outcome=target)
        if not matches:
            return '—'
        r=matches[0]
        return f"{r['correct']}/{r['wrong']}/{r['ties']} ({r['pairs']})"
    append_table(lines,'来源 起点 三步风险对三步事故 JP对首生事故 任务出界对首出界 S分对安全到达 JP可区分车辆',[
      [g,'t' if lead==0 else f't−{lead}',rank_cell(rows,'window','three'),rank_cell(rows,'jp','incident'),
       rank_cell(rows,'task_offroad','offroad'),rank_cell(rows,'s_score','safe'),
       *[f"{r['comparable_cars']}/{r['n_cars']}" for r in pick(rows,prediction='jp',outcome='incident')]]
      for g in ('B','D') for lead in LEADS
      for rows in [pick(table['ranking_summary'],source=g,sample='case',lead=lead,cohort='all')] if rows])
    lines+=['每格依次为正确、错误、预测同分和已排除真实平局后的可区分动作对分母。'
            f'按车等权结果与对照见 [ranking_summary.csv]({d}/ranking_summary.csv)，逐车分母见 '
            f'[ranking_per_vehicle.csv]({d}/ranking_per_vehicle.csv)。'
            '一次分支只观察一种真实结局，不能凭单次结果判定概率错误。']
    append_table(lines,'来源 样本 起点 预测 车辆 预测均值 观察均值 Brier',[
         [g,'出界' if z=='case' else '对照','t' if not h else f't−{h}',p,r['n_cars'],fmt(r['p']),fmt(r['observed']),fmt(r['brier'])]
         for g,z in itertools.product(('B','D'),('case','control'))
         for h,p in ((0,'immediate'),(2,'window'),(5,'tail'),(5,'jp'))
         for r in pick(table['conditional_calibration'],source=g,sample=z,lead=h,prediction=p,cohort='all')])
    lines+=[f'条件校准先对每车去重候选平均，再在各车间平均。尾值真值为三步后才首次发生事故。'
           f'[完整分项]({d}/conditional_calibration.csv)仅适用于当前选样，不外推总体。','',
           '## 机会与决策环节','',
           '按原动作和安全到达替代动作比较。先查有无安全候选，再查是否至少一个安全候选综合分更高。'
           '若无更高分但有 JP 更低的成功候选，列为收益压过风险。若所有成功候选的 JP 都更高，列为反向。'
           '其余为相等或不可判。搜索损失单列，限两轮最佳序列分高于 S 返回且其首动作单独执行成功而 S 首动作未成功的情况。'
           '未真实执行完整三步序列，不从整段序列分数推断首动作收益。']
    append_table(lines, '来源 起点 车数 去重动作 无成功候选 有更高S成功 收益压过风险 JP反向 平局 S救回 加权丢失 回退丢失',[[
        g,'t' if not h else f't−{h}',*[r[k] for k in ('n','unique','no_safe_candidate','higher_S_success',
               'lower_JP_but_return_loss','JP_inversion','tie_unclear','S_recovered','S_mix_lost_success','S_fallback_lost_success')]]
        for g in ('B','D') for h in LEADS
        for r in pick(table['classification'],source=g,lead=h,sample='case',cohort='all')])
    lines+=['在五个起点都能复现的出界车上，按 t−10、t−5、t−3、t−2、t 分别核对有安全替代动作的车数和 S 实际单步救回数。']
    for g in ('B','D'):
        rows=pick(table['classification'],source=g,sample='case',cohort='common')
        if rows:
            lines.append(f"- {g} 共 {rows[0]['n']} 辆，"+'、'.join(f"{r['possible']}/{r['S_recovered']}" for r in sorted(rows,key=lambda v:-v['lead']))+'。')
    lines+=['','### 主起点解释','']
    for g in ('B','D'):
        summary=pick(table['classification'],source=g,sample='case',cohort='all',lead=5)
        if not summary:
            continue
        c=summary[0]
        r=pick(table['ranking_summary'],source=g,sample='case',cohort='all',lead=5,prediction='jp',outcome='incident')[0]
        v=pick(table['transfers'],source=g,sample='control',origin='S',lead=5,cohort='all')
        extra=f"匹配对照中 S 导致 {v[0]['success_to_accident']}/{v[0]['n']} 辆转事故、{v[0]['to_timeout']} 辆转无事故超时。" if v else ''
        lines.append(f"- {g} 侧 {c['n']} 辆中，只有 {c['possible']} 辆在首动作集合内出现安全替代，"
                     f"其中 {c['higher_S_success']} 辆的成功替代在同一 Actor 后续口径下评分比原动作高，"
                     f"S 实际首动作救回 {c['S_recovered']} 辆。{extra}"
                     f"JP 排序只有 {r['comparable_cars']} 辆提供可区分动作对，按车正确比例均值为 {fmt(r['mean_correct'])}。")
    lines+=['候选中事后可获得的安全到达仅为机会估计，不能当成 MPPI 实际成绩。','',
            '## 成本与复现','',
            f"候选规划 {cost['planner_calls']} 车次，逻辑候选隐转移 {cost['planner_candidate_latent_steps']}，"
            f"含填充实际 {cost['planner_padded_latent_steps']}，另有完整序列重评分 {cost['rescore_padded_latent_steps']} 和"
            f"诊断评分 {cost['diagnostic_sequence_latent_steps']+cost['diagnostic_first_action_latent_steps']} 次隐转移。"
            f"原轨迹重建、基准重放、替代分支分别 {cost['reference_scene_steps']}、{cost['baseline_scene_steps']}、"
            f"{cost['intervention_scene_steps']} 场景步。分片耗时合计 {cost['wall_s']:.1f} s，不含加载和落盘。",'',
            f'每个首动作与真实结果见 [actions.csv]({d}/actions.csv)，各来源映射见 [source_map.csv]({d}/source_map.csv)，'
            f'完整序列及其预测见 [sequences.csv]({d}/sequences.csv)，规划器原始 FP32 接受和回退分数见 [plans.csv]({d}/plans.csv)。'
            '另算的序列分数受批量数值误差影响，实际接受按原规划推理批次判定。'
            '逐起点快照及输入标识保存在同一目录的 B、D 子目录。','',
            '在 pilot_02_mppi 下依次执行 `./run.sh intervention.py --check` 和 `./run.sh intervention.py`。']
    return '\n'.join(lines)+'\n'


def summarize(root):
    table,cost=collect(root)
    reduce_table(table)
    bootstrap(table)
    for k,rows in table.items():
        write(root/(k+'.csv'),rows)
    save(root/'cost.json',json.dumps(dict(cost),indent=2)+'\n')
    text=report(root,table,cost)
    save(root/'intervention.md',text.replace(str(root.relative_to(ROOT))+'/', './'))
    save(ROOT/'intervention.md',text)
    print(f"Saved {len(table['states'])} state records, {len(table['actions'])} unique actions in {root}")


if __name__=='__main__':
    import sys
    summarize(Path(sys.argv[1]).resolve())
