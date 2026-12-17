"""C_v12 training counters. All reads are local, no simulator or learning imports."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
sys.path.insert(0,str(ROOT.parent))
from C_v11.driving_tables import table

def read(p):
    return json.loads(p.read_text())

def lines(p):
    return [json.loads(t) for t in p.read_text().splitlines() if t.strip()]

SPEC=read(ROOT/'configs/experiment.json')
GROUPS=SPEC['training_order']
BP=SPEC['safety']['b_P']

def gradients(g, complete=True):
    path=ROOT/g/'logs'
    data=lines(path/'training.jsonl')
    schedule={r['gradient_updates']:r for r in data if r['gradient_updates']%2000==0}
    trace=lines(path/'m1.jsonl')
    if complete:
        assert sorted(schedule)==[r['step'] for r in trace]==list(range(2000,300001,2000))
    for r in trace:
        if r['step'] not in schedule:continue
        j=schedule[r['step']]
        e=j['empirical']
        m=j['metrics']
        lam=e['lambda_eff']
        assert lam==r['lambda_eff'] and (r['step']>100000 or not lam)
        if g[0]=='R':
            r.update(after_clip=min(20.,r['grad_norm']),p_obs=e['p_obs'],d_k=e['d_k'],budget=BP*e['d_k'],b_P=BP,
                reward_applied=r['g_R']/(1+lam),safety_applied=r['g_explicit'],safety_local=r['g_C'])
        for k in ('cos_temporal','cos_reward_full_stop','cos_safety_full_stop','cos_selected'):
            if r.get(k) is not None:
                r[k]=np.clip(r[k],-1.,1.)
                r[k.replace('cos_','angle_deg_')]=np.degrees(np.arccos(r[k]))
        if not lam:
            assert r['safety_applied']==0
        r.update(model=g,method=g[0],seed=int(g[1]),q_obs=e['q_obs'],pred_Q=m['pred_Q'],pred_P=m.get('pred_P'),
                 masked_actor_risk=m['cost_batch']*BP,clip=float(r['grad_norm']>20),
                 violation=e['p_obs']-r['budget'],beta=e['beta'],nominal_beta=e['nominal_beta'],
                 latest_feedback=e['at'],feedback_window=e['window_n'],feedback_d_k=e['feedback_d_k'],
                 ema=e['ema_cost'],integral=e['I'],lambda_pid=e['lambda_pid'],
                 weighted_ratio=r['safety_applied']/r['reward_applied'] if r['reward_applied'] else None,
                 **{k:m.get(k) for k in ('rd_mse','rd_ce','J_D','J_T','J_P','pi_loss','pi_entropy','total_loss')})
        yield r

def summarize(partial=False):
    rows,mechanism,resources,load=[],[],[],[]
    for g in GROUPS:
        p=ROOT/g/'logs'
        if partial and not (p/'m1.jsonl').exists():continue
        gg=list(gradients(g,not partial))
        rows+=gg
        if partial and not (p/'complete.json').exists():continue
        end=read(p/'complete.json')
        assert end['gradient_updates']==300000 and end['total_world_steps']==310000
        assert end['readout_updates']==(0 if g[0]=='R' else 300000)
        assert end['supervision']['pending_vehicles']==0
        for k in (100000,200000,300000):
            assert (ROOT/g/f'checkpoints/resume-{k:08d}.pt').is_file()
        pid=end['pid_post']
        assert pid['n']==pid['observed']==200000 and pid['active']==end['pid_totals']['active']
        glog=pd.DataFrame(gg)
        fb=pd.DataFrame(lines(p/'feedback.jsonl'))
        assert fb.new_vehicles.sum()==end['mc']['completed']==end['supervision']['formal_completed_vehicles']
        assert len(fb)==fb['at'].nunique()
        for part,start,stop in [('all',0,300000),('early',0,100000),('post',100000,300000),('late',250000,300000)]:
            keep=glog[(glog.step>start)&(glog.step<=stop)]
            means=keep.drop(columns=['step','seed']).mean(numeric_only=True).to_dict()
            fresh=fb[(fb['at']>start)&(fb['at']<=stop)]
            n=int(fresh.new_vehicles.sum())
            if not n:raise ValueError(f'No fresh vehicles {g}/{part}')
            extra={}
            if part in ('post','all'):
                u=pid if part=='post' else end['pid_totals']
                extra=dict(active_updates=u['active'],active_fraction=u['active']/u['n'],mean_lambda=u['sum_lam']/u['n'],
                           peak_lambda=u['peak'],over_budget_fraction=u['violations']/u['observed'],
                           mean_excess_pp=100*u['sum_physical_excess']/u['observed'],
                           excess_if_violated_pp=100*u['sum_physical_excess']/u['violations'] if u['violations'] else None,
                           mean_signed_pp=100*BP*u['sum_violation']/u['observed'])
            first=end['first_risk'] or {}
            mechanism.append(dict(**means,**extra,model=g,method=g[0],seed=int(g[1]),segment=part,diagnostic_batches=len(keep),
                activation_update=pid['first_active'] or None,first_risk_step=first.get('step'),first_risk_norm=first.get('applied'),
                first_risk_lambda=first.get('lambda_eff'),calibration_rate=end['calibration_100k']['p_obs'],
                new_vehicles=n,actual_completed_accident_rate=np.average(fresh.new_rate,weights=fresh.new_vehicles),
                actual_completed_mean_cost=np.average(fresh.new_q,weights=fresh.new_vehicles)))
        gpu=[dict(step=0,**read(ROOT/g/'configs/resolved.json')['startup_gpu'])]
        gpu.extend(dict(step=r['gradient_updates'],**r['gpu']) for r in lines(p/'training.jsonl') if r.get('gpu'))
        load.extend(dict(model=g,**x) for x in gpu)
        warm=end['warmup']
        init=warm['readout'] or {}
        peak=end['peak_gpu_bytes']/2**30
        res=dict(model=g,method=g[0],seed=int(g[1]),updates=end['gradient_updates'],world_steps=end['total_world_steps'],
            agent_interactions=end['agent_transitions'],formal_agent_interactions=end['training_agent_transitions'],
            completed_vehicles=end['mc']['completed'],first_life_transitions=end['replay_committed_transitions'],
            formal_collector_commits=end['replay_committed_transitions']-end['warmup_committed'],
            excluded_crossing=end['supervision']['excluded_crossing'],task_actions=end['supervision']['supervised_actions'],
            safety_actions=end['mc']['actions'],joint_updates=end['mc']['updates'],
            warmup_frames=warm['committed'],warmup_lives=warm['lives'],warmup_interactions=warm['vehicles'],
            warmup_seconds=warm['seconds'],prefit_frames=init.get('train_frames',0),prefit_updates=init.get('offline_updates',0),
            prefit_seconds=init.get('total_seconds',0),readout_updates=end['readout_updates'],readout_seconds=end['readout_seconds'],
            updates_per_second=end['gradient_updates']/end['train_seconds'],peak_allocated_gib=peak,
            gpu_wall_hours=end['wall_seconds']/3600,**{k:end[k] for k in ('train_seconds','eval_seconds','wall_seconds','checkpoint_seconds','downtime_seconds')})
        resources.append(res)
    for name,items in [('gradients',rows),('mechanism',mechanism),('resources',resources),('gpu_load',load)]:
        if items:pd.DataFrame(items).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
    if partial:return
    assert len(rows)==1500 and len(mechanism)==40 and len(resources)==10
    plot(pd.DataFrame(rows))
    return pd.DataFrame(mechanism).set_index(['model','segment']),pd.DataFrame(resources).set_index('model')

def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'axes.unicode_minus':False})
    fig,axes=plt.subplots(3,2,figsize=(11,8.5),constrained_layout=True)
    colors=dict(R='#545c66',B='#007b60',D='#244fb3',A='#b95612')
    for ax,(key,label) in zip(axes.flat,[('reward_applied','实际加权收益梯度'),('safety_applied','实际加权风险梯度'),
        ('reward_temporal','收益跨步增量（未加权）'),('safety_temporal','风险跨步增量（未加权）'),
        ('lambda_eff','有效乘子'),('adam_step','Actor 参数位移')]):
        for m,color in colors.items():
            df=data[data.method==m]
            if not df[key].notna().any():continue
            for g,s in df.groupby('model'):
                if m!='A':ax.plot(s.step/1000,s[key],lw=.7,color=color,alpha=.24)
            a=df.groupby('step')[key].mean()
            ax.plot(a.index/1000,a,label=m if m!='A' else 'A1',ls='--' if m=='A' else '-',lw=1.3,color=color)
        ax.axvline(100,ls=':',lw=1,color='.4')
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('正式更新（千次）')
        ax.set_ylabel(label)
        ax.grid(axis='y',color='.9')
    axes[0,0].legend(ncol=4,fontsize=8,frameon=False)
    fig.savefig(ROOT/'figures/gradients.png',dpi=160)
    plt.close(fig)

def describe(m,r):
    st=read(ROOT/'reports/short_test.json')
    p=m.xs('post',level='segment')
    gpu=pd.read_csv(OUT/'gpu_load.csv')
    def loads():
        for g in GROUPS:
            samples=gpu[(gpu.model==g)&(gpu.step>0)]
            if samples.empty:
                yield (g,0,'—','—','—',f'{r.loc[g,"updates_per_second"]:.2f}')
                continue
            yield (g,len(samples),f'{samples.utilization_gpu_pct.mean():.1f}%',
                   f'{samples.memory_used_mib.mean()/1024:.2f}',f'{samples.power_draw_w.mean():.0f}',
                   f'{r.loc[g,"updates_per_second"]:.2f}')
    def f(n,d=4):
        return f"{n:.{d}f}" if pd.notna(n) else '—'
    def row(g,v):
        return (g,f(v.calibration_rate*100,2),f(v.activation_update,0),f(v.first_risk_step,0),
          f(v.first_risk_norm,8),f'{v.active_fraction:.2%}',f(v.mean_lambda),f(v.peak_lambda),
          f'{v.actual_completed_accident_rate:.2%}',f'{v.over_budget_fraction:.2%}',f(v.mean_excess_pp,2),f(v.excess_if_violated_pp,2))
    return '\n\n'.join([
        '## 训练中的首生安全反馈与 Actor 梯度',
        '训练使用混合偏好和随机动作，评估使用默认偏好和确定性动作。标定列为 100K 时本组最近 2,048 辆合格首生车的真实事故率。'
        '归一化常数 b_P 固定为 154/2,048。每批真实采集若有新完结车辆，刷新一次反馈和有效乘子，其间复用。'
        '100K 按实测事故率除以 b_P 初始化当前及上一时刻 EMA，历史误差为该比值减 1，积分置零。'
        '物理预算在 100K 为 7.5195%，300K 为 7.3661%，此时名义课程系数 0.5。'
        '反馈事故率按新完成车辆计算。更新超预算比例与平均正超额比较每一步最新 2,048 辆窗口和当步预算，未超出计零，条件均值只取超出时的更新。'
        '这些量仅统计 100K 后 20 万次更新，超额单位为百分点。首非零指显式加权风险梯度首次有贡献的更新号。',
        table(['组','标定 %','首次 λ>0','首非零','首次范数','激活率','平均 λ','峰值 λ','新车事故率','超预算比例','平均正超额','条件均值'],
              (row(g,v) for g,v in p.iterrows())),
        '下表每 2K 抽取当次实际训练批次，按诊断点等权平均。收益含起点熵，风险按 b_P 归一化。'
        '两侧增量是 full 减 stop，梯度方向取负损失梯度。先计算每次有效夹角再取均值，零范数时记缺失。'
        '实际项分别计入 1/(1+λ) 和 λ/(1+λ)。A、B 的跨步风险增量只在诊断中计算。R 没有展开，其裁剪后范数按上限 20 还原。',
        table(['组','区间 K','‖Δ收益‖','‖Δ风险‖','增量夹角 °','加权收益','加权风险','加权跨步风险','裁剪前','裁剪后','Adam 位移','尺度','熵'],
            ((g,label,*[f(v.get(k),d) for k,d in [('reward_temporal',5),('safety_temporal',5),('angle_deg_temporal',1),
               ('reward_applied',5),('safety_applied',5),('safety_temporal_applied',5),('grad_norm',5),('after_clip',5),('adam_step',5),('scale',3),('pi_entropy',3)]])
             for g in GROUPS for part,label in [('early','0–100'),('post','100–300'),('late','250–300')] for v in [m.loc[g,part]])),
        '![反馈、风险、收益及参数变化](figures/gradients.png)',
        '## 从零训练与计算成本',
        '本机 C_v11 只复用实现。随机初始化的 1,126 维输入共享策略在 10,000 张 WOMD 训练地图、Classic 动力学、90 步及 16 并行场景下学习。'
        '每组分别完成 625 个均匀随机采集批次，然后从第 1 次正式更新执行指定路径。100 万行主 Replay 每批 256 个完整 H=3 窗口，近期 20 万行占半批。'
        '两条监督队列和 PID 共用合格首生车辆，热身和跨界轨迹仅进入主池。任务结局覆盖首次事故动作，安全监督持续至真实结束。'
        '所有组沿用 V10-I，P/M 的 TD 和完整结局监督与共享表征隔离，保留即时成本监督。'
        '过程价值扣除终点奖励，折扣 0.95。任务价值按 93 类结局学习，折扣 0.99，终点幅度乘一次。累计成本均值按成员 PᵢMᵢ 计算，折扣 0.997，仅作辅助。'
        '显式约束使用不折扣的首次事故概率，同帧事故到达计事故。真实反馈只来自训练车。',
        'R 用原局部更新。A、B、D 的三步想象从真实观测重新编码开始，按四种联合事件概率分别传播仍在驾驶与保持无事故的权重。'
        'A 双侧截断，B 仅收益跨步，D 双侧跨步。截断仅作用于后继隐状态。相同路径计算使用相同噪声和 Q 抽头。'
        '每次只按起点局部价值更新一次尺度，熵只在起点加入。想象状态不回写 Replay 或 PID，单一路径不能表达所有事件条件下的后继分布。'
        '每个想象组仅以本次完整热身数据拟合读出 3 轮，批量 1,024，Adam 学习率 0.001。正式期在真实批次上每步独立更新一次，读出监督与主网络隔离。',
        f"独立短测使用 {st['disposable_updates']} 次副本更新，成功短测主体耗时 {st['seconds']:.2f} 秒。"
        f"A/B/D 前向和损失最大差为 {st['max_abs_values']:.2g}、{st['max_abs_loss']:.2g}。"
        f"零乘子 B、D 最大梯度差 {st['lambda_zero_max_abs']:.2g}。测试乘子 0.3 时 B−A 和 D−B 两条增量范数分别为 "
        f"{st['reward_path']:.6f}、{st['risk_path']:.6f}，D−B 与加权风险增量最大差 {st['max_abs_weighted_risk_identity']:.3g}。"
        f"恢复后实际动作、采样相同，更新后权重最大差 {st['resume_max_abs_weights']:.3g}。"
        '首次短测读取模型元数据时遇到 torch.Size，改为只对张量做参数比较后通过。见[独立短测](reports/short_test.json)。',
        table(['组','正式更新','世界步含热身','全车交互','有效首生提交','合格首生车','热身秒','预拟合帧 / 次 / 秒','在线读出秒','训练秒','存盘秒','评估秒','墙钟秒','峰值 GiB'],
          ((g,f'{int(x.updates):,}',f'{int(x.world_steps):,}',f'{int(x.agent_interactions):,}',f'{int(x.first_life_transitions):,}',
            f'{int(x.completed_vehicles):,}',f(x.warmup_seconds,2),f'{int(x.prefit_frames):,} / {int(x.prefit_updates)} / {x.prefit_seconds:.2f}',
            f(x.readout_seconds,1),f(x.train_seconds,1),f(x.checkpoint_seconds,1),f(x.eval_seconds,1),f(x.wall_seconds,1),f(x.peak_allocated_gib,2))
            for g,x in r.iterrows())),
        f"累计 {int(r.updates.sum()):,} 次正式更新，{int(r.world_steps.sum()):,} 世界步，{int(r.agent_interactions.sum()):,} 条受控车辆转移，"
        f"{int(r.first_life_transitions.sum()):,} 条有效首生提交。另计读出初始化 {int(r.prefit_updates.sum()):,} 次，在线读出 {int(r.readout_updates.sum()):,} 次。"
        f"训练合计 {r.train_seconds.sum()/3600:.2f} 小时，单卡各次运行端到端共 {r.gpu_wall_hours.sum():.2f} 小时，含闭环评估 {r.eval_seconds.sum()/60:.1f} 分钟，"
        f"断点停机及未提交尾段另计 {r.downtime_seconds.sum():.1f} 秒。按各组实际启动计时，排队不计入本组成本。训练秒包含采集、读出和诊断，单列存档与评估。"
        '在线读出计时来自 CUDA 事件，已含在训练秒内。峰值为训练进程 PyTorch 分配量，同卡使用情况为启动和每 50K 的快照。不同时间的主机负载限制了对算法耗时差的归因。',
        table(['组','训练快照数','整卡利用率','整卡已用 GiB','整卡功率 W','每秒正式更新'],loads()),
        '上表取 GPU 0 每 50K 的整卡快照均值，含其他作业。每秒更新按本组训练用时计算。整卡瞬时功率无法给出本任务独占的能耗。',
        '系统盘空间耗尽时，B1 最后一条可读监督梯度记录为 185,315。恢复本组 180K 完整存档后，'
        '重算与归档重叠的 701 条首生记录、701 条安全梯度、288 条反馈及 2 条跨步梯度记录逐条一致。'
        '正式统计只计生效的轨迹。A1 首次启动在写场景隔离记录时退出，尚未采集。迁移该目录后从零启动。'
        'A1 两次启动相隔约 20 分钟，属于组间停机，未计入 B1 或 A1 墙钟。存储位置变化和同卡负载均会影响墙钟结果。',
        '[梯度](analysis/gradients.csv) · [分时段统计](analysis/mechanism.csv) · [计算量](analysis/resources.csv) · [GPU 负载](analysis/gpu_load.csv) · [运行与恢复](RUN.md)'
    ])

if __name__=='__main__':
    summarize('--partial' in sys.argv)
