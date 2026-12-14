"""C_v8 CPU-only summaries. No simulator, model construction, or parameter updates."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
sys.path.insert(0,str(ROOT.parent))
from C_v7.telemetry_cv7 import read
from driving_report import STYLE, THEME, GRID, MID, table, plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

SPEC=read(ROOT/'configs/experiment.json')
FOLDERS={'D0':ROOT.parent/'C_v7/D',**{g:ROOT/g for g in SPEC['formal_new_updates']}}
LREF=SPEC['L_ref']
CUTOFF=SPEC['grad_clip_norm']
BANDS=['1–10','11–30','31–60','61–90']
LIMITS=[0,10,30,60,90]
NAN=float('nan')


def records(path):
    with path.open() as f:
        for line in f:
            if line.endswith('\n'):
                yield json.loads(line)


def checkpoints(folder, cfg, last):
    # Odd multiples of 25K lie between adjacent 2K training records.
    import torch
    for k in cfg['milestones']:
        if k>last or k%2000==0:
            continue
        p=folder/'checkpoints'/f'step-{k:08d}.pt'
        x=torch.load(p, map_location='cpu', mmap=True, weights_only=False)
        assert x['gradient_updates']==k==x['last_metrics']['actor_update_count']
        yield dict(gradient_updates=k,metrics=x['last_metrics'],grad_diag=x['grad_diag'],
                   checkpoint_only=True,**{field:x[field] for field in (
                       'train_seconds','agent_transitions','training_agent_transitions','replay_committed_transitions',
                       'replay_total_rows','new_updates','total_world_steps','initial_counts','supervision')})
        del x


def trace(group,row):
    step=row['gradient_updates']
    base=row['initial_counts']
    logged=not row.get('checkpoint_only')
    # Some fields in older logs are absent. Only E changes the drive gradient.
    x=dict(group=group,step=step,source='training' if logged else 'checkpoint',new_updates=row['new_updates'],
           train_seconds=row['train_seconds'],world_steps=row['total_world_steps'],
           agent_transitions=row['agent_transitions'],unique_maps=row.get('map_sampling',{}).get('unique_maps'),
           timestamp=row.get('timestamp'),replay_total_rows=row['replay_total_rows'],**row['metrics'],**row['grad_diag'])
    x.setdefault('actor_saturation',NAN)
    if group!='E':
        x.setdefault('g_drive_raw',x['g_drive'])
        x.setdefault('g_drive_effective',x['g_drive'])
    x['ratio_task_drive']=x['g_task']/(x['g_drive_effective']+1e-8)
    x['ratio_drive_eff_raw']=x['g_drive_effective']/(x['g_drive_raw']+1e-8)
    x['clip_world']=int(x['grad_norm']>CUTOFF)
    x['clip_actor']=int(x['pi_grad_norm']>CUTOFF)
    x['dynamic_cost']=row['empirical']['c_emp'] if logged and (step==16 or step%50000==0) else NAN
    for key in ('agent_transitions','training_agent_transitions','replay_committed_transitions','total_world_steps'):
        x['new_'+key]=row[key]-base.get(key,0)
    return x


def supervision(group,row):
    s=row['supervision']
    b=row['initial_counts'].get('outcome_counts',{})
    x=dict(group=group,step=row['gradient_updates'],**s)
    for field,label in [('formal_completed_vehicles','formal'),('supervised_vehicles','vehicles'),
                        ('supervised_actions','actions'),('updates','updates'),('supervised_updates','supervised_updates')]:
        x['new_'+field]=s[field]-b.get(label,0)
    v,n,u=(x['new_'+k] for k in ('supervised_vehicles','supervised_actions','supervised_updates'))
    x['new_joint_fraction']=u/x['new_updates']
    x['new_vehicles_each']=v/u if u else NAN
    x['new_actions_each']=n/u if u else NAN
    for k,d,nkey,label in [('mean_completion_delay_world_steps',v,'supervised_vehicles','completion_delay'),
                          ('mean_action_delay_world_steps',n,'supervised_actions','action_delay'),
                          ('mean_completion_delay_updates',v,'supervised_vehicles','update_delay')]:
        x['new_'+k]=(s[k]*s[nkey]-b.get(label,0))/d if d else NAN
    return x


def replay_stats(lengths,cfg,last):
    # One placeholder row per life. The FIFO permits a partial oldest life
    # only when it still contains an entire H+1-state sequence.
    ends=np.cumsum(lengths+1)
    assert ends[-1]==last['replay_total_rows'] and lengths.sum()==last['replay_committed_transitions']
    res={}
    for tag,bound in [('fifo',cfg['runtime']['replay_capacity']),('recent',cfg['recent_replay_rows'])]:
        floor=max(0,ends[-1]-bound)
        actions=np.maximum(0,ends-np.maximum(ends-lengths-1,floor)-1)
        eligible=actions>=cfg['horizon']
        res[tag+'_rows']=min(bound,ends[-1])
        res[tag+'_sampleable_transitions']=actions[eligible].sum()
        res[tag+'_eligible_spans']=eligible.sum()
        res[tag+'_legal_starts']=(actions[eligible]-cfg['horizon']+1).sum()
    return res


def episodes(folder,world_end):
    rows=[]
    for e in records(folder/'logs/episodes.jsonl'):
        if e['world_steps']>world_end:
            break
        rows.append((e['world_steps'],e['episode_length'],e['collision_steps']>0,e['offroad_steps']>0,e['success']))
    return pd.DataFrame(rows,columns=['world','length','collision','offroad','success'])


def lengths_summary(traffic,group,begin,end):
    # Actual first-life duration can exceed task-decision length after an accident.
    v=traffic[(traffic.world>begin) & (traffic.world<=end)]
    v=v[v.world-SPEC['parallel_envs']*v.length>=SPEC['warmup_world_steps']]
    for label,s in v.groupby(pd.cut(v.length,LIMITS,labels=BANDS),observed=True):
        bad=s.collision | s.offroad
        yield dict(group=group,begin_world=begin,end_world=end,life_length=label,vehicles=len(s),
                   incident=int(bad.sum()),incident_fraction=bad.mean(),collision_fraction=s.collision.mean(),
                   offroad_fraction=s.offroad.mean(),safe_success=(s.success&~bad).mean())


def task_records(group,folder,stop,all_joint,per_life):
    data=[]
    for d in records(folder/'logs/task_grad.jsonl'):
        if d['step']>stop:
            break
        if not d['joint'] or 'lengths' not in d:
            data.append(d)
            continue
        lengths=d.pop('lengths')
        labels=d.pop('classes')
        n=len(lengths)
        weight_sum=0.
        for length,k in zip(lengths,labels,strict=True):
            reference=1/(length*n)
            weight=1/(LREF*n) if group=='A' else reference
            weight_sum+=weight*length
            per_life.append(dict(group=group,step=d['step'],length=length,incident=k in (90,91),
                                 outcome=k,N=n,per_action=weight,per_vehicle=weight*length,
                                 reference_action=reference,reference_vehicle=1./n,action_ratio=weight/reference))
        assert np.isclose(d['weight_sum'],weight_sum,atol=1e-5)
        data.append(d)
        all_joint.append(dict(group=group,N=n,actions=sum(lengths),mean_length=np.mean(lengths),**d))
    return pd.DataFrame(data)


def summarize_tasks(group,grad,series):
    for x in series:
        if x['step']%50000 and x is not series[-1]:
            continue
        if grad.empty:
            continue
        f=x['new_joint_fraction']
        v=grad[grad.step<=x['step']]
        z=v[v.joint]
        w=v[~v.joint]
        # Stratify the sampled gradient diagnostics by all actual joint updates.
        td=(1-f)*w.grad_td.mean()+(f*z.grad_td.mean() if f else 0.)
        out=f*z.grad_outcome.mean() if f else 0.
        yield dict(**x,td_only_probes=len(w),joint_probes=len(z),td_only=w.grad_td.mean(),
                   joint_td=z.grad_td.mean(),joint_outcome=z.grad_outcome.mean(),cos=z['cos'].mean(),
                   estimated_norm_td=td,estimated_norm_outcome=out,
                   outcome_norm_fraction=out/(td+out) if td+out>0 else NAN,
                   mean_joint_weight=z['weight_sum'].mean() if 'weight_sum' in z else NAN,
                   world_grad_preclip=z.grad_preclip.mean() if 'grad_preclip' in z else NAN,
                   world_clip_fraction=z.clipped.mean() if 'clipped' in z else NAN,
                   world_delta=z.delta_world.mean() if 'delta_world' in z else NAN)


def summary_cost(group,cfg,last,done,lengths):
    base=last['initial_counts']
    u=last['new_updates']
    t=last['train_seconds']
    budget=FOLDERS[group]/'configs/cost_budget_100k.json'
    row=dict(group=group,complete=done,start=cfg['start_time'],end=last['timestamp'],
             stop=last['gradient_updates'],updates=u,seconds=t,updates_per_second=u/t,
             world_steps=last['total_world_steps']-base.get('total_world_steps',0),
             all_agent_steps=last['agent_transitions']-base.get('agent_transitions',0),
             policy_agent_steps=last['training_agent_transitions']-base.get('training_agent_transitions',0),
             first_life_writes=last['replay_committed_transitions']-base.get('replay_committed_transitions',0),
             params=cfg['runtime']['trainable_parameters'],task_params=cfg['runtime']['task_parameters'],
             d100k=read(budget)['c_emp'] if budget.exists() else NAN,**replay_stats(lengths,cfg,last))
    row.update({'parent_'+k:v for k,v in base.items() if k!='outcome_counts'})
    row['policy_agent_steps_s']=row['policy_agent_steps']/t
    return row


def windows(train):
    for group,x in train[train.source.eq('training') & train.step.gt(16)].groupby('group',sort=False):
        for hi,y in x.groupby(((x.step-1)//50000+1)*50000):
            w=dict(group=group,start=int(hi-50000),stop=int(y.step.max()),observations=len(y))
            for k in ('total_loss','value_loss','task_td','pi_scale','pi_entropy','q_drive','q_total','m_sg',
                      'clean_m_sg','p_safe','actor_saturation','g_drive_raw','g_drive_effective','g_task',
                      'cos_drive_task','ratio_drive_eff_raw','ratio_task_drive','g_R','g_C_raw','g_C_weighted',
                      'grad_ratio_rho_g','cos_gR_gC','cost_batch','ema_cost','lambda_pid','lambda_eff'):
                w[k]=y[k].dropna().median() if y[k].notna().any() else NAN
            yield dict(**w,budget=y.d_k.iloc[-1],dynamic_cost=y.dynamic_cost.iloc[-1],
                       lambda_positive=y.lambda_eff.gt(0).mean(),cos_negative=y.cos_drive_task.lt(0).mean(),
                       safety_ratio_max=y.grad_ratio_rho_g.max(),clip_world=y.clip_world.mean(),clip_actor=y.clip_actor.mean())


def task_lengths(lives):
    if lives.empty:
        return
    for group,v in lives.groupby('group',sort=False):
        for band,d in v.groupby(pd.cut(v.length,LIMITS,labels=BANDS),observed=True):
            yield dict(group=group,task_length=band,vehicles=len(d),actions=d.length.sum(),
                       incidents=int(d.incident.sum()),incident_fraction=d.incident.mean(),
                       mean_weight_per_action=d.per_vehicle.sum()/d.length.sum(),
                       mean_weight_per_vehicle=d.per_vehicle.mean(),
                       mean_reference_per_vehicle=d.reference_vehicle.mean(),
                       share=d.per_vehicle.sum()/v.per_vehicle.sum(),
                       reference_share=d.reference_vehicle.sum()/v.reference_vehicle.sum(),
                       total_ratio=d.per_vehicle.sum()/d.reference_vehicle.sum())


def collect(partial):
    tables={key:[] for key in ['training_series','training_cost','supervision_series','supervision',
        'gpu_snapshots','joint_updates','task_lengths_raw','life_lengths']}
    warm=SPEC['warmup_world_steps']
    parent=episodes(FOLDERS['D0'],310000)
    for g,folder in FOLDERS.items():
        fin=folder/'logs/complete.json'
        log=folder/'logs/training.jsonl'
        if not partial and not fin.exists():
            raise FileNotFoundError(fin)
        if not log.exists():
            continue
        done=fin.exists()
        rows=list(records(log))
        if not rows:
            continue
        cfg=read(folder/'configs/resolved.json')
        last=read(fin) if done else rows[-1]
        stop=last['gradient_updates']
        if done and stop!=300000:
            raise ValueError(f'Unexpected completion step in {fin}')
        if done and rows[-1]['gradient_updates']!=stop:
            raise ValueError('Missing final telemetry for '+g)
        rows.extend(checkpoints(folder,cfg,stop))
        rows.sort(key=lambda r:r['gradient_updates'])
        s=[]
        if cfg.get('startup_gpu'):
            tables['gpu_snapshots'].append(dict(group=g,event='startup',step=cfg['start_updates'],**cfg['startup_gpu']))
        for r in rows:
            tables['training_series'].append(trace(g,r))
            s.append(supervision(g,r))
            if r.get('gpu'):
                tables['gpu_snapshots'].append(dict(group=g,event='training',step=r['gradient_updates'],**r['gpu']))
        tables['supervision_series'].extend(s)
        base=last['initial_counts']
        world=last['total_world_steps']
        initial=base.get('total_world_steps',0)
        traffic=parent if g=='D0' else episodes(folder,world)
        lengths=traffic.length.to_numpy()
        assert lengths.sum()==last['replay_committed_transitions']-base.get('replay_committed_transitions',0)
        if initial:
            lengths=np.r_[parent[parent.world<=initial].length.to_numpy(),lengths]
        tables['training_cost'].append(summary_cost(g,cfg,last,done,lengths))
        for lo,hi in [(initial,world)]+([(warm+200000,world)] if not initial and world>warm+200000 else []):
            tables['life_lengths'].extend(lengths_summary(traffic,g,lo,hi))
        grad=task_records(g,folder,stop,tables['joint_updates'],tables['task_lengths_raw'])
        if g=='A' and done:
            assert grad.joint.sum()==s[-1]['new_supervised_updates']
            assert s[-1]['new_supervised_actions']==sum(x['length'] for x in tables['task_lengths_raw'] if x['group']=='A')
        tables['supervision'].extend(summarize_tasks(g,grad,s))
    tables={k:pd.DataFrame(v) for k,v in tables.items()}
    tables['training_windows']=pd.DataFrame(windows(tables['training_series']))
    tables['task_lengths']=pd.DataFrame(task_lengths(tables.pop('task_lengths_raw')))
    return tables


def save_plot(fig,name):
    dst=ROOT/'figures'/f'{name}.png'
    tmp=dst.with_suffix('.partial')
    fig.savefig(tmp,format='png',facecolor='white',dpi=155)
    tmp.replace(dst)
    plt.close(fig)


def plots(m):
    traces=m['training_series']
    # Keep the fixed logging cadence for the rolling medians across groups.
    train=traces[(traces.source=='training')&(traces.step>16)]
    spec=[
        ('08_actor_gradients','训练中的 Actor 梯度与安全项',
        [('g_drive_effective','过程梯度范数（实际生效）'),('g_task','任务梯度范数'),
         ('cos_drive_task','过程与任务梯度余弦'),('grad_ratio_rho_g','加权成本梯度 / 奖励梯度')]),
        ('pid_training','安全成本与 PID 调度',
        [('ema_cost','累计成本批均值的 EMA'),('d_k','预算'),('lambda_pid','原始 PID 乘子'),('lambda_eff','有效乘子')])]
    for filename,title,fields in spec:
        fig,axs=plt.subplots(2,2,figsize=(13.7,8.4))
        fig.subplots_adjust(left=.075,right=.982,bottom=.132,top=.798,wspace=.22,hspace=.4)
        fig.text(.04,.936,title+'   ·   200K 后',size=17,weight='bold')
        handles=[]
        for g,x in train[train.step>200000].groupby('group',sort=False):
            color,marker,ls=STYLE[g]
            handles.append(Line2D([],[],color=color,ls=ls,marker=marker,lw=2,ms=6,label=g))
            for ax,(field,label) in zip(axs.flat,fields):
                median=x[field].rolling(5,min_periods=1).median()
                ax.plot(x.step/1000,median,color=color,marker=marker,markevery=5,ls=ls,
                        lw=1.9,ms=5,mew=.6,mec='white')
                ax.set_title(label,loc='left',size=12)
                ax.set_xlim(200,301)
                ax.grid(axis='y',color=GRID,lw=.7)
        fig.legend(handles=handles,ncol=len(handles),bbox_to_anchor=(.034,.91),loc='upper left')
        fig.text(.5,.065,'累计正式梯度更新（千次）',ha='center',color=MID)
        fig.text(.04,.018,'每 2K 次更新记录一次。显示最近五个记录点的中位数，起点处按已有点计算。D0 与 R 重合时后者覆盖前者。',color=MID,fontsize=9.6)
        save_plot(fig,filename)
    v=m['task_lengths']
    if v.empty or 'A' not in v.group.unique():
        return
    d=v[v.group=='A']
    fig,ax=plt.subplots(figsize=(9.6,5.6))
    fig.subplots_adjust(top=.72,bottom=.18,left=.08,right=.975)
    xx=np.arange(len(d))
    fig.text(.045,.9,'A 组完整轨迹监督权重占比',size=17,weight='bold')
    for n,key,label,color in [(-.19,'reference_share','原始逐车等权','#405974'),(.19,'share','固定参考长度','#B74B12')]:
        b=ax.bar(xx+n,d[key],width=.37,color=color,label=label)
        ax.bar_label(b,labels=[f'{y:.1%}' for y in d[key]],padding=3,fontsize=10)
    ax.grid(axis='y',color=GRID,lw=.7)
    ax.set_xticks(xx,d.task_length.tolist())
    ax.set_ylim(0,max(d.reference_share.max(),d.share.max())*1.17)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('首生至首次决定性事件的有效动作数',labelpad=10)
    fig.legend(ncol=2,bbox_to_anchor=(.035,.866),loc='upper left')
    fig.text(.045,.022,'同一批 A 组轨迹按两种规则重算。仅为展示构成而归一化，训练中未按批次总权重再次归一化。',color=MID,fontsize=9.6)
    save_plot(fig,'supervision_length')


def fmt(v,style='.4f'):
    return '—' if pd.isna(v) else format(v,style)


def duration(seconds):
    h,rem=divmod(round(seconds),3600)
    return f'{h}:{rem//60:02d}:{rem%60:02d}'


def report(m,partial):
    lines=['## 训练成本与监督强度']
    add=lines.append
    if partial:
        add('**阶段数据。** 未完成组截至最近已记录的训练步，尚未落盘的节点留空。')
    t=m['training_cost']
    a=t[t.group!='D0']
    if len(a):
        add(f'本轮新增 {a.updates.sum():,} 次更新、{a.world_steps.sum():,} 个世界步、{a.all_agent_steps.sum():,} 个车辆转移，'
            f'首生写入 {a.first_life_writes.sum():,} 个转移。记录训练用时合计 {duration(a.seconds.sum())}，'
            f'扣除训练队列内的评估，折合每秒 {a.updates.sum()/a.seconds.sum():.2f} 次更新。')
    add(table('组|截至|新增更新|世界步|全部车步|正式车步|首生写入|全池可采样|近期可采样|用时|更新/s|100K 标定',
          ([r.group,r.stop,f'{r.updates:,}',f'{r.world_steps:,}',f'{r.all_agent_steps:,}',f'{r.policy_agent_steps:,}',
            f'{r.first_life_writes:,}',f'{r.fifo_sampleable_transitions:,}',f'{r.recent_sampleable_transitions:,}',
            duration(r.seconds),fmt(r.updates_per_second,'.2f'),fmt(r.d100k)] for r in t.itertuples())))
    tr=m['training_series']
    b=tr[(tr.group=='D0')&(tr.step==200000)].iloc[0]
    add(f'D0 只列历史用量，本轮合计不计入。R、E、A、B 分别扣除共同起点的 {int(b.world_steps):,} 世界步、'
        f'{int(b.agent_transitions):,} 车步和 {int(b.new_replay_committed_transitions):,} 个首生转移。'
        'C 的世界步和全部车步包含热身。正式车步含重生后的在线交互，首生写入仅计新增完整首生的动作转移。'
        '末端全池 100 万行、近期 20 万行中，可采样数按至少含一个 H=3 窗口的在池轨迹段计算并去掉初始占位行，近期属于全池子集。')
    fields=['task_td','total_loss','q_total','cost_batch','lambda_eff','g_task','g_drive']
    right=tr[tr.group=='R'].set_index('step')[fields]
    if len(right):
        left=tr[tr.group=='D0'].set_index('step').loc[right.index,fields]
        diff=(left-right).abs()
        add(f'R 与 D0 共 {len(right)} 个同更新数记录点，任务 TD 损失、总损失、合并价值、累计成本批均值、'
            f'实际乘子、任务与过程梯度范数的最大绝对差为 {diff.to_numpy().max():.5g}。'
            '这只检验同一起点、同一随机流下的恢复一致性，不能估计跨训练种子波动。')
    gpu=m['gpu_snapshots']
    real=gpu[(gpu.group!='D0') & (gpu.event=='training')]
    if len(real):
        add(f'训练设备 {real.name.iloc[0]}。每 50K 更新记录整卡快照。{len(real)} 个运行期采样点的 GPU 利用率中位数'
            f' {real.utilization_gpu_pct.median():.0f}%，显存占用中位数 {real.memory_used_mib.median()/1024:.2f} GiB，'
            f'采样最大值 {real.memory_used_mib.max()/1024:.2f} GiB。整卡快照含同卡其他任务，无法反推出本任务独占显存或耗电量。')
    add('[训练开销及起止时间](analysis/training_cost.csv) · [整卡快照](analysis/gpu_snapshots.csv)')
    add('### Actor 的任务项与安全项')
    win=m['training_windows']
    recent=win[win.start.ge(200000)]
    add(table('组 / 区间 K|过程原始|过程有效|任务|过程与任务余弦|负余弦占比|成本原始|加权成本|加权成本/奖励|奖励与成本余弦',
          ([f'{r.group} {r.start//1000}–{r.stop//1000}',fmt(r.g_drive_raw,'.5f'),fmt(r.g_drive_effective,'.5f'),
            fmt(r.g_task,'.5f'),fmt(r.cos_drive_task,'.3f'),fmt(r.cos_negative,'.1%'),fmt(r.g_C_raw,'.5f'),
            fmt(r.g_C_weighted,'.5f'),fmt(r.grad_ratio_rho_g,'.3f'),fmt(r.cos_gR_gC,'.3f')] for r in recent.itertuples())))
    add(table('组 / 区间 K|过程价值|任务项|合计|预测成功|熵|RunningScale|动作饱和|乘子为正|世界模型裁剪',
          ([f'{r.group} {r.start//1000}–{r.stop//1000}',fmt(r.q_drive),fmt(r.clean_m_sg),fmt(r.q_total),fmt(r.p_safe,'.1%'),
            fmt(r.pi_entropy,'.2f'),fmt(r.pi_scale),fmt(r.actor_saturation,'.1%'),fmt(r.lambda_positive,'.1%'),
            fmt(r.clip_world,'.1%')] for r in recent.itertuples())))
    add('表内按每 2K 更新的训练批采样，连续量为区间中位数，各列独立计算。任务项含起点幅度和动作前无事故掩码，成功概率在仍有效的无事故状态上统计。'
        '饱和指有效 Actor 动作中绝对值大于 0.95 的维度占比，D0 原日志未记录。成本梯度乘实际乘子后与含熵项的奖励梯度比较。'
        '世界模型裁剪按更新前全模型梯度范数超过 20 的采样比例。')
    if 'E' in recent.group.unique():
        e=tr[(tr.group=='E')&(tr.source=='training')]
        add(f'E 组有效过程梯度与原始梯度范数之比中位数为 {e.ratio_drive_eff_raw.median():.3f}。仅首次事故前的过程向量乘 0.5，'
            '事故后的过程梯度保留。负余弦说明局部方向相反，不能直接据此认定有害。')
    add('![训练梯度](figures/08_actor_gradients.png)')
    init=tr[tr.group.isin(['D0','C']) & tr.step.isin([16,2000,10000,50000,100000])]
    add(table('早期采样|预测成功|任务项|任务梯度|过程梯度|总价值|任务 TD 损失',
          ([r.group+'@'+str(r.step),fmt(r.p_safe,'.2%'),fmt(r.clean_m_sg),fmt(r.g_task,'.6f'),fmt(r.g_drive_effective,'.6f'),
            fmt(r.q_total),fmt(r.task_td)] for r in init.itertuples())))
    add('早期表从第 16 次更新开始。两模型的在线采样分布会随策略改变。初始化同输入比较另见梯度验证。')
    add('### 经验成本、预测和安全预算')
    pid=tr[tr.step.ge(150000)&tr.step.mod(25000).eq(0)]
    add(table('节点|近期经验|即时真值|即时预测|累计批均值|EMA|预算|积分|PID|β|实际乘子',
          ([f'{r.group}@{r.step//1000}K',*[fmt(getattr(r,k)) for k in
          ['dynamic_cost','actual_cost','predicted_cost','cost_batch','ema_cost','d_k','I','lambda_pid','beta','lambda_eff']]]
          for r in pid.itertuples())))
    add('近期经验来自每 50K 重算的 empirical.c_emp，基于近期完整首生的真实折扣事故帧成本，按车辆、合法窗口、有效状态加权。'
        '未重算的节点不沿用旧值。固定校准值来自 100K，沿课程生成预算。'
        '即时真值和即时预测取当前 Replay 批的事故帧与 10 倍正类加权头。累计批均值来自 Actor 动作的 Cost Value，'
        '由 PID 平滑后参与预算比较。表中各来源的状态和动作分布不同，不能相减充当校准误差。')
    add('![PID 调度](figures/pid_training.png)')
    add('[全部遥测](analysis/training_series.csv) · [训练窗口](analysis/training_windows.csv)')
    add('### 完整结局监督')
    summary=m['supervision'].groupby('group',sort=False).tail(1)
    add(table('组|参与车数|有效动作|联合更新|占比|联合探针数|TD 梯度|结局梯度|余弦|结局范数占比估计',
          ([r.group,f'{r.new_supervised_vehicles:,}',f'{r.new_supervised_actions:,}',f'{r.new_supervised_updates:,}',
            fmt(r.new_joint_fraction,'.2%'),r.joint_probes,fmt(r.joint_td),fmt(r.joint_outcome),fmt(r.cos,'.3f'),
            fmt(r.outcome_norm_fraction,'.2%')] for r in summary.itertuples())))
    add('每车从首生到首次事故、成功或超时计一次监督，决定性动作计入。R、E、A、B 只计分叉后新增监督。'
        '表中梯度为联合更新时编码器与任务网络的裁剪前范数均值，已含 0.1 任务系数与各半的损失权重。'
        'A 全量记录联合更新，其余每 100 次联合更新采一次。结局范数占比先按联合更新真实频率加权，再除以结局与 TD 两项范数之和，'
        'TD 单独更新取低频探针。该比例不能直接解释为参数位移或闭环收益贡献。')
    lives=m['life_lengths']
    local=lives[lives.begin_world.eq(210000)&lives.life_length.eq('1–10')]
    if not local.empty:
        add('200K 之后，将完整首生长度 1 至 10 步归为短轨迹。事故车辆占比为 '+
            '、'.join(f'{r.group} {r.incident}/{r.vehicles}（{r.incident_fraction:.2%}）' for r in local.itertuples())+'。'
            '统计依据完整首生的实测时长，事故后的状态也计入时长。')
    joint=m['joint_updates']
    if not joint.empty and 'A' in joint.group.unique():
        j=joint[joint.group=='A']
        lengths=m['task_lengths']
        add(table('A 有效动作|车辆数|事故占比|每动作均重|每车均重|原规则权重占比|本组权重占比|绝对权重比',
              ([r.task_length,r.vehicles,fmt(r.incident_fraction,'.2%'),fmt(r.mean_weight_per_action,'.5f'),fmt(r.mean_weight_per_vehicle),
                fmt(r.reference_share,'.2%'),fmt(r.share,'.2%'),fmt(r.total_ratio,'.3f')] for r in lengths[lengths.group=='A'].itertuples())))
        add('此处长度截至首次决定性动作，可能短于完整首生。原规则按同一批 A 组车辆反算。权重占比仅在分析时除以总量，'
            f'绝对权重比保留总量变化。固定参考长度 {LREF:.5f}，每批权重之和均值 {j.weight_sum.mean():.4f}，原规则恒为 1。')
        add(table('A 联合更新|均值|P05|P50|P95',
              ([title,*[fmt(value,'.5f') for value in [j[k].mean(),*j[k].quantile([.05,.5,.95])]]]
               for k,title in [('weight_sum','权重和'),('grad_td','任务 TD 梯度'),('grad_outcome','结局梯度'),
                               ('grad_preclip','世界模型裁剪前梯度'),('delta_world','世界模型参数改变量 L2')])))
        add(f'联合更新裁剪 {int(j.clipped.sum())}/{len(j)}（{j.clipped.mean():.2%}）。参数改变量实测世界模型优化器本次更新的所有有梯度参数。'
            '仅 A 记录每次联合更新的完整裁剪与位移。权重构成与整体强度同时变化，不能从闭环差异中分离二者。')
        add('![长度权重分配](figures/supervision_length.png)')
    add('[监督计数](analysis/supervision_series.csv) · [监督强度](analysis/supervision.csv) · [长度分布](analysis/task_lengths.csv) · [完整首生长度](analysis/life_lengths.csv) · [联合更新记录](analysis/joint_updates.csv)')
    dst=ROOT/'reports/training.md'
    temp=dst.with_suffix('.partial')
    temp.write_text('\n\n'.join(filter(None,lines))+'\n')
    temp.replace(dst)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    m=collect(args.partial)
    for k,d in m.items():
        target=OUT/(k+'.csv')
        tmp=target.with_suffix('.partial')
        d.to_csv(tmp,index=False,float_format='%.10g')
        tmp.replace(target)
    with plt.rc_context(THEME):
        plots(m)
    report(m,args.partial)
    print(m['training_cost'][['group','stop','updates','updates_per_second','first_life_writes']].to_string(index=False))


if __name__=='__main__':
    main()
