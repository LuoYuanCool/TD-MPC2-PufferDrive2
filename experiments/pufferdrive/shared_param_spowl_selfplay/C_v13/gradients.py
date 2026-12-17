"""Refresh C_v13 training diagnostics with ./cpu.sh gradients.py.

Read only the matching, newline-terminated 2K records of m1/training.
No learner import, checkpoint loading, environment, GPU job or polling.
"""
import csv
import io
import json
import math
import os
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
CSV = HERE/'gradient_metrics.csv'
MD = HERE/'GRADIENTS.md'
FIG = HERE/'figures/gradients.png'
SPEC = json.loads((HERE/'configs/experiment.json').read_text())
GROUPS = SPEC['training_order']
START, EVERY = int(SPEC['safety_start']), int(SPEC['mechanism_interval'])
PHASES = ('pre100k', '100k_200k', '200k_300k')
KEYS = 'experiment model method seed step phase risk_path risk_active timestamp'.split()
CLOCKS = ('training_world_steps total_world_steps agent_transitions training_agent_transitions '
          'replay_committed_transitions warmup_committed train_seconds wall_seconds '
          'eval_seconds checkpoint_seconds downtime_seconds readout_updates readout_seconds peak_gpu_bytes').split()
SPEED = ('interval_updates interval_train_seconds interval_wall_seconds updates_per_s wall_updates_per_s '
         'interval_updates_per_s interval_wall_updates_per_s training_agents_per_s '
         'first_life_transitions first_life_per_s peak_gpu_gib').split()
PID = ('pid_updates pid_active pid_first_active pid_active_fraction pid_sum_lam pid_mean_lam '
       'interval_active interval_active_fraction interval_mean_lam first_risk_step first_risk_applied').split()
V11 = ('lambda_eff b_P p_obs d_k budget reward_stop reward_full safety_stop safety_full '
       'reward_temporal safety_temporal cos_reward_full_stop cos_safety_full_stop cos_temporal cos_selected '
       'reward_applied safety_applied reward_temporal_applied safety_temporal_applied safety_if_full_increment '
       'grad_norm after_clip adam_step scale').split()
NEW = ('return_only_applied entropy_applied old_entropy_applied entropy_cos entropy_new entropy_old valid risk_valid').split()
DERIVED = ('entropy_angle_deg entropy_norm_ratio entropy_change_applied entropy_to_return safety_to_reward '
           'selected_angle_deg applied_angle_deg temporal_angle_deg safety_full_stop_deg reward_full_stop_deg '
           'clip_fraction').split()
STATS = ('pi_loss pi_unconstrained_loss pi_entropy pi_grad_norm pred_Q pred_P J_D J_T J_P pi_scale '
         'cost_batch q_drive clean_m_sg p_safe q_obs feedback feedback_d_k ema_cost e I D '
         'lambda_pid beta nominal_beta violation vehicles window_n at rd_mse rd_ce total_loss').split()
AXIS = ('pos neg sat abs_mu sigma jac risk_pos_n risk_neg_n risk_sat_n sat_strong_n '
        'weak_n strong_n lost_n inward_n inward_lost_n ga_norm gu_norm weak lost inward_fraction '
        'inward_lost risk_sat risk_pos risk_neg inward_lost_all norm_ratio').split()
AXIS += [f'{version}_{mode}d_{variable}' for version in ('old','new')
         for variable in ('mu','log_std') for mode in ('','abs_')]
VARS = [f'{axis}_{key}' for axis in ('long','steer') for key in AXIS]
TRACK = ('return_only_applied entropy_applied old_entropy_applied reward_applied safety_applied '
         'safety_temporal_applied grad_norm adam_step long_risk_sat long_lost long_inward_lost').split()
COLUMNS = KEYS + CLOCKS + SPEED + PID + V11 + NEW + DERIVED + STATS + VARS
COLUMNS += [prefix+k for prefix in ('delta_','from100k_') for k in TRACK]


def publish(path, data):
    """Unique temporary names keep concurrent, identical refreshes independent."""
    temp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_bytes(data)
    temp.replace(path)


def records(path, key):
    result={}
    if not path.is_file():
        return result
    with path.open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):
                break
            if not line.strip():
                continue
            row=json.loads(line)
            k=int(row[key])
            # In particular exclude the 5008 batch boundary with 5000 metrics.
            if k>0 and k%EVERY==0:
                if k in result:
                    raise ValueError(f'Duplicate step {k} in {path}')
                result[k]=row
    return result


def divide(x,y):
    return x/y if x is not None and y is not None and y>0 else None


def degrees(cosine):
    return math.degrees(math.acos(max(-1.,min(1.,cosine)))) if cosine is not None else None


def difference(x,y):
    return x-y if x is not None and y is not None else None


def join(model,g,t,prev,anchor):
    k=g['step']
    metrics=t['metrics']
    pid=t['pid_totals']
    assert k==t['gradient_updates']==pid['n']==metrics['actor_update_count']
    assert k==t['grad_diag']['step']
    assert math.isclose(metrics['lambda_eff'],g['lambda_eff'],abs_tol=1e-10,rel_tol=1e-6)
    if k<=START:
        assert g['lambda_eff']==0 and g['safety_applied']==0 and pid['active']==0
    if model[0]=='B':
        assert g['safety_temporal_applied']==0
    row=dict(experiment='C_v13',model=model,method=model[0],seed=int(model[1:]),step=k,
             phase=PHASES[int(k>START)+int(k>200000)],risk_path='full' if model[0]=='D' else 'stop',
             risk_active=int(g['lambda_eff']>0),timestamp=t['timestamp'])
    for table,columns in [(g,V11+NEW+VARS),(t,CLOCKS),(metrics,STATS)]:
        row.update({c:table.get(c) for c in columns})
    dt=t['train_seconds']-prev.get('train_seconds',0.)
    wall=t['wall_seconds']-prev.get('wall_seconds',0.)
    dk=k-prev.get('step',0)
    recent=pid['active']-prev.get('pid_active',0)
    total=t['replay_committed_transitions']-t['warmup_committed']
    first=t.get('first_risk') or {}
    row.update(interval_updates=dk,interval_train_seconds=dt,interval_wall_seconds=wall,
               updates_per_s=divide(k,t['train_seconds']),wall_updates_per_s=divide(k,t['wall_seconds']),
               interval_updates_per_s=divide(dk,dt),interval_wall_updates_per_s=divide(dk,wall),
               training_agents_per_s=divide(t['training_agent_transitions'],t['train_seconds']),
               first_life_transitions=total,first_life_per_s=divide(total,t['train_seconds']),
               peak_gpu_gib=divide(t['peak_gpu_bytes'],2**30),pid_updates=k,pid_active=pid['active'],
               pid_first_active=pid['first_active'] or None,pid_active_fraction=divide(pid['active'],k),
               pid_sum_lam=pid['sum_lam'],pid_mean_lam=divide(pid['sum_lam'],k),
               interval_active=recent,interval_active_fraction=divide(recent,dk),
               interval_mean_lam=divide(pid['sum_lam']-prev.get('pid_sum_lam',0.),dk),
               first_risk_step=first.get('step'),first_risk_applied=first.get('applied'))
    h,old,cosine=g['entropy_applied'],g['old_entropy_applied'],g['entropy_cos']
    angle=degrees(g['cos_selected'])
    # ||g_new - g_old|| for the paired, already coefficient-weighted entropy
    # on this same graph. The remaining loss terms would cancel before clipping.
    delta=math.sqrt(max(0.,h*h+old*old-2*h*old*cosine)) if cosine is not None else None
    ratio=divide(h,old) if old>1e-12 else None
    row.update(entropy_angle_deg=degrees(cosine),entropy_norm_ratio=ratio,entropy_change_applied=delta,
               entropy_to_return=divide(h,g['return_only_applied']),
               safety_to_reward=divide(g['safety_applied'],g['reward_applied']),
               selected_angle_deg=angle,
               applied_angle_deg=angle if g['safety_applied']>0 and g['reward_applied']>0 else None,
               temporal_angle_deg=degrees(g['cos_temporal']),
               safety_full_stop_deg=degrees(g['cos_safety_full_stop']),
               reward_full_stop_deg=degrees(g['cos_reward_full_stop']),
               clip_fraction=divide(g['after_clip'],g['grad_norm']))
    for axis in ('long_','steer_'):
        for name in ('pos','neg','sat'):
            row[axis+'risk_'+name]=divide(g.get(axis+'risk_'+name+'_n'),g['risk_valid'])
        row[axis+'inward_lost_all']=divide(g[axis+'inward_lost_n'],g['risk_valid'])
        row[axis+'norm_ratio']=(divide(g[axis+'gu_norm'],g[axis+'ga_norm'])
                                if g[axis+'ga_norm']>1e-7 else None)
    for name in TRACK:
        row['delta_'+name]=difference(row[name],prev.get(name)) if dk==EVERY else None
        row['from100k_'+name]=difference(row[name],anchor.get(name)) if k>START else None
    return row


def read_group(model):
    folder=HERE/model/'logs'
    paired=records(folder/'m1.jsonl','step')
    train=records(folder/'training.jsonl','gradient_updates')
    rows=[]
    anchor={}
    for k in sorted(paired.keys() & train.keys()):
        record=join(model,paired[k],train[k],rows[-1] if rows else {},anchor)
        rows.append(record)
        if k==START:
            anchor=record
    return rows


def stat(rows,name,fn=fmean):
    x=[r[name] for r in rows if r[name] is not None]
    return fn(x) if x else None


def val(x):
    return 'NA' if x is None else f'{x:.4g}'


def pct(x):
    return 'NA' if x is None else f'{x:.1%}'


def frac(num,den):
    return 'NA' if num is None or not den else f'{num:,}/{den:,} ({num/den:.1%})'


def pooled(rows,num,den):
    if any(r[num] is None or r[den] is None for r in rows):
        return 'NA'
    return frac(sum(r[num] for r in rows),sum(r[den] for r in rows))


def stages(grouped):
    for model,rows in grouped.items():
        for phase in PHASES:
            points=[r for r in rows if r['phase']==phase]
            if points:
                yield model,f"{points[0]['step']//1000}–{points[-1]['step']//1000}",points


def compare_prefix(grouped):
    parts=[]
    # B/D's chosen risk gradients need not agree even before the multiplier
    # activates. Compare only shared forward and actual-update diagnostics.
    keys=['reward_applied','entropy_applied','grad_norm','adam_step','J_P','training_agent_transitions']
    for seed in (1,2,3):
        b,d=({r['step']:r for r in grouped.get(m+str(seed),[]) if r['step']<=START} for m in 'BD')
        shared=sorted(b.keys() & d.keys())
        if not shared:
            continue
        count=sum(any(b[k][name]!=d[k][name] for name in keys) for k in shared)
        parts.append(f'种子 {seed} 已配对 {len(shared)}/{START//EVERY} 个记录点，其中 {count} 个至少一项不同。')
    return ''.join(parts) or '尚无同种子 B、D 的共同记录点。'



def table(lines, header, rows):
    lines += ['| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)]
    for r in rows:
        assert len(r)==len(header)
        lines.append('| '+' | '.join(str(x) for x in r)+' |')
    lines.append('')


def norm_ratio(points,axis):
    a=sum(r[axis+'_ga_norm']**2 for r in points)
    u=sum(r[axis+'_gu_norm']**2 for r in points)
    return val(math.sqrt(u/a)) if a>1e-14 else 'NA'


def by_valid(points,key):
    return val(divide(sum(r[key]*r['valid'] for r in points),sum(r['valid'] for r in points)))


def report(grouped):
    points=[r for rows in grouped.values() for r in rows]
    latest=[rows[-1] for rows in grouped.values() if rows]
    expected=sum(SPEC['formal_new_updates'].values())//EVERY
    lines=['# C_v13 训练中的 Actor 梯度与吞吐','']
    if not points:
        lines += [f'待定。当前 0/{expected} 个 2K 节点同时具备完整的训练与梯度日志。尚无可报告的 C_v13 正式梯度或吞吐数据。','',
                  '在 C_v13 目录执行 `./cpu.sh gradients.py` 可从各组正式日志重建[逐节点表](gradient_metrics.csv)。取得首个配对节点后生成图和阶段分析。','']
        return '\n'.join(lines)
    early=[r for r in points if r['step']<=START]
    live=[r for r in points if r['risk_active']]
    lines += [f'已有 {len(latest)}/{len(GROUPS)} 组、{len(points)}/{expected} 个配对节点。'
              f'前 100K 的 {len(early)} 个节点中，实际加权安全梯度非零的有 {sum(r["safety_applied"]>0 for r in early)} 个。'
              f'全程已有 {len(live)} 个节点的 λ 大于零。'
              f'所有有效节点的新旧熵梯度夹角中位数为 {val(stat(points,"entropy_angle_deg",median))}°，'
              f'范数比中位数为 {val(stat(points,"entropy_norm_ratio",median))}。','',
              '每 2K 记录该步真实随机训练批次。仅纳入 m1 与 training 都已写完且更新号一致的记录。'
              '恢复训练时尚未存档的末段可能回退。各节点来自连续训练，当前各组进度也可能不同。'
              '表中梯度随访问分布和网络同时变化，驾驶效应另见[闭环评估](DRIVING.md)，固定输入比较见[共同状态](COMMON.md)。','',
              '## 吞吐与进度','']
    table(lines,['组','最新 K','已记录点','训练秒','墙钟秒','更新/s','最近区间更新/s','墙钟更新/s','全车转移/s','提交首生转移/s','峰值 GiB'],
          ([r['model'],r['step']//1000,len(grouped[r['model']])]+[val(r[k]) for k in
            ('train_seconds','wall_seconds','updates_per_s','interval_updates_per_s','wall_updates_per_s',
             'training_agents_per_s','first_life_per_s','peak_gpu_gib')] for r in latest))
    lines += ['训练计时从随机热身后开始，含在线读出和诊断，扣除评估与存档耗时。最近区间以相邻配对节点的更新数差除以训练秒差。'
              '墙钟含启动、热身、此前评估与存档，停机另计。其余速率按正式训练累计量除以训练秒。'
              '首生转移按热身后提交的完整轨迹计，可能跨热身边界。峰值取训练进程的 Torch 分配记录。','',
              '## 前 100K 和安全乘子启动','',
              '第 1 至 100,000 次更新的 λ 固定为零。100K 以本组已完结车辆的反馈初始化控制器。'
              '风险导数在此之前也可测得。首次激活和首次安全梯度非零均按逐步记录，未出现时记为 NA。','',
              compare_prefix(grouped)+' 对比量为训练车辆交互数、J_P、含熵收益与熵本身的加权范数、裁剪前范数和 Adam 位移，逐项按原值比较。'
              '上述检查不覆盖两个记录点之间的所有参数。','']
    table(lines,['组','λ 首次激活步','首次安全梯度步','首次加权安全范数','最新 λ','最新反馈事故率','最新预算','累计激活更新'],
          ([r['model'],r['pid_first_active'] or 'NA',r['first_risk_step'] or 'NA',val(r['first_risk_applied']),
            val(r['lambda_eff']),pct(r['p_obs']) if r['vehicles'] else 'NA',pct(r['budget']),frac(r['pid_active'],r['step'])] for r in latest))
    blocks=list(stages(grouped))
    terms=('return_only_applied','entropy_applied','reward_applied','reward_temporal_applied',
           'safety_applied','safety_temporal_applied','safety_if_full_increment','grad_norm','after_clip','adam_step')
    lines += ['## 实际更新及跨步梯度','',
              '阶段按 100K、200K 划分，边界计入前段。范围只写实际配对节点，范数按节点等权。'
              '激活比例按区间内每一次正式更新累计，若出现跨段缺失则该段不报比例。','']
    def active(ps):
        if any(r['interval_updates']!=EVERY for r in ps):
            return 'NA'
        return pooled(ps,'interval_active','interval_updates')
    table(lines,['组与记录范围 K','点数','激活更新','不含熵收益','新熵','含熵收益','收益跨步','安全','实际安全跨步','若开安全跨步','裁剪前','裁剪后','Adam 位移'],
          ([f'{m} {scope}',len(ps),active(ps)]+[val(stat(ps,k)) for k in terms] for m,scope,ps in blocks))
    lines += ['收益按 1/(1+λ) 加权，熵另含训练系数。安全梯度按 λ/(1+λ) 加权并除以 b_P。'
              '各分量先按向量相加再求合成范数，分项范数不能直接相加。跨步列取同批 full 减 stop 的向量范数。'
              '两组均开启收益跨步。B 的安全梯度保留直接路径，实际安全跨步为零。若开安全跨步一列对 B 是假设量，对 D 是实际量。','',
              '## 同批新旧熵与梯度方向','',
              '旧熵只在同一网络、起点和噪声上计算诊断。新旧角和新旧比取各节点夹角、范数比的中位数。'
              '差向量列由新旧加权范数及余弦还原，取裁剪前 ‖新熵梯度 − 旧熵梯度‖ 均值。'
              '收益与安全夹角按增收益、降风险方向，限两项实际加权范数均非零的节点。零向量夹角或空分母记 NA。','']
    table(lines,['组与记录范围 K','旧熵范数均值','新熵范数均值','差向量均值','新旧比','有效角数','新旧角 °','收益与安全角 °','收益 full/stop °','安全 full/stop °'],
          ([f'{m} {scope}']+[val(stat(ps,k)) for k in ('old_entropy_applied','entropy_applied','entropy_change_applied')]+
           [val(stat(ps,'entropy_norm_ratio',median)),sum(r['entropy_angle_deg'] is not None for r in ps)]+
           [val(stat(ps,k,median)) for k in ('entropy_angle_deg','applied_angle_deg','reward_full_stop_deg','safety_full_stop_deg')]
           for m,scope,ps in blocks))
    lines += ['### 熵对起点策略输出的导数','',
              '下表按全部有效起点加权，包含事故后仍可行动的状态。μ 为压缩前均值，σ 为标准差。'
              '导数列取两个动作维度合计的缩放熵对所列维度输出的绝对导数均值，未乘训练系数、起点权重和乘子分母。'
              '它们与整网参数上的实际加权范数分开统计。','']
    table(lines,['组与记录范围 K','维度','μ 绝对值','σ','1−a²','旧熵对 μ','新熵对 μ','旧熵对 logσ','新熵对 logσ'],
          ([f'{m} {scope}',name]+[by_valid(ps,axis+'_'+k) for k in
            ('abs_mu','sigma','jac','old_abs_d_mu','new_abs_d_mu','old_abs_d_log_std','new_abs_d_log_std')]
           for m,scope,ps in blocks for axis,name in [('long','纵向'),('steer','转向')]))
    since=[r for r in latest if r['from100k_grad_norm'] is not None]
    if since:
        lines += ['### 本组最新节点相对 100K 的变化','',
                  '下列差值均为两个节点的范数相减。两步使用各自的真实批次，不能将差异单独归因于启动安全乘子。','']
        table(lines,['组','最新 K','不含熵收益','新熵','含熵收益','安全','安全跨步','裁剪前','Adam 位移'],
              ([r['model'],r['step']//1000]+[val(r['from100k_'+k]) for k in
               ('return_only_applied','entropy_applied','reward_applied','safety_applied','safety_temporal_applied',
                'grad_norm','adam_step')] for r in since))
    lines += ['## 首动作饱和与风险导数','',
              '每个起点取 B 的 stop 或 D 的 full 风险路径。只保留动作前尚无事故的有效起点。'
              '用未除以 b_P、未乘 λ 的三步首次事故概率，分别对动作 a 和压缩前 u 求导，记为 gₐ、gᵤ。'
              '饱和取 abs(a) ≥ 0.99，原弱取 abs(gₐ) ≤ 1e−7。原强且 abs(gᵤ) ≤ 1e−7 计转弱。'
              '在饱和且原强的动作中，a·gₐ > 0 表示模型预测的降风险方向向内。各列合并计数，范数比在合并样本上重算。'
              '训练批次可重复抽到同一车辆或状态，比例只描述抽样动作。','']
    for axis,title in [('long','纵向'),('steer','转向')]:
        def rate(ps,key,den='risk_valid'):
            return pooled(ps,axis+'_'+key,axis+'_'+den if den!='risk_valid' else den)
        lines += ['### '+title,'']
        table(lines,['组与记录范围 K','正饱和','负饱和','总饱和','原弱','转弱 / 原强','向内 / 饱和原强','转弱 / 向内','‖gᵤ‖ / ‖gₐ‖'],
              ([f'{m} {scope}']+[rate(ps,k) for k in ('risk_pos_n','risk_neg_n','risk_sat_n','weak_n')]+
               [rate(ps,'lost_n','strong_n'),rate(ps,'inward_n','sat_strong_n'),rate(ps,'inward_lost_n','inward_n'),
                norm_ratio(ps,axis)] for m,scope,ps in blocks))
    lines += ['![每 2K 的梯度、饱和与吞吐](figures/gradients.png)','',
              '[逐节点 CSV](gradient_metrics.csv) 的 delta_ 列为相邻 2K 节点差，from100k_ 列为后续节点减去本组 100K。'
              '这些差值比较标量，未记录跨批次梯度向量。long_sat、steer_sat 以所有有效起点为分母，包含事故后仍可行动的起点。'
              '带 risk_sat 的列及上表排除事故后动作。空值为 NA。','']
    return '\n'.join(lines)


def plot(grouped):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,7.3))
    panels=[('entropy_applied','Weighted entropy norm',1),('safety_applied','Weighted safety norm',1),
            ('safety_temporal_applied','Applied temporal safety norm',1),
            ('long_risk_sat','Saturated longitudinal actions (%)',100),
            ('long_inward_lost','Inward signals weakened (%)',100),
            ('updates_per_s','Cumulative training updates/s',1)]
    for ax,(key,label,scale) in zip(axes.flat,panels):
        ax.axvspan(0,START/1000,color='#eef2f7')
        ax.axvline(START/1000,lw=.8,color='#97a2b3')
        for model,rows in grouped.items():
            if not rows:
                continue
            xy={r['step']:r[key] for r in rows}
            xs=range(EVERY,rows[-1]['step']+1,EVERY)
            ys=[xy[k]*scale if xy.get(k) is not None else math.nan for k in xs]
            color=['#007c85','#7652b1','#bd5727'][rows[0]['seed']-1]
            ax.plot([x/1000 for x in xs],ys,ls='-' if model[0]=='D' else '--',color=color,
                    label=model,marker='.',ms=3.2,lw=1.1,alpha=.9)
        ax.set_title(label,fontsize=11)
        ax.set_xlim(0,300)
        ax.set_ylim(bottom=0,top=102 if scale==100 else None)
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=9)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=6,frameon=False)
    fig.supxlabel('Actor updates (K)    |    Shaded region: inactive safety multiplier',fontsize=10)
    fig.tight_layout(rect=(0,.03,1,.94))
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=135)
    plt.close(fig)
    publish(FIG,buf.getvalue())


def main():
    grouped={model:read_group(model) for model in GROUPS}
    rows=[r for items in grouped.values() for r in items]
    text=io.StringIO(newline='')
    writer=csv.DictWriter(text,fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    csv_data=text.getvalue().encode()
    md_data=report(grouped).encode()
    changed=not CSV.is_file() or CSV.read_bytes()!=csv_data
    if rows and (changed or not FIG.is_file() or FIG.stat().st_mtime<Path(__file__).stat().st_mtime):
        FIG.parent.mkdir(exist_ok=True)
        plot(grouped)
    if changed:
        publish(CSV,csv_data)
    if not MD.is_file() or MD.read_bytes()!=md_data:
        publish(MD,md_data)
    print(f'gradient_metrics.csv: {len(rows)} matched records, {len(COLUMNS)} columns')


if __name__=='__main__':
    main()
