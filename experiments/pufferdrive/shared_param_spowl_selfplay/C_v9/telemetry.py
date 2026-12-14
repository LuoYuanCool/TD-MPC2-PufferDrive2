"""Summarize measured (not replayed) feedback, supervision and throughput for C_v9."""
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from driving_report import THEME, COLORS, save
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
CAL=json.loads((ROOT/'configs/calibration.json').read_text())

def lines(p):
    return [json.loads(r) for r in p.read_text().splitlines() if r.strip()]

def roll(group, complete=True):
    loc=ROOT/group/'logs'
    rows=lines(loc/'training.jsonl')
    end=json.loads((loc/'complete.json').read_text()) if complete else rows[-1]
    step=end['gradient_updates']
    n=end['new_updates']
    old=end['initial_counts']
    x=end['pid_totals']
    mc=end['mc']
    cfg=json.loads((ROOT/group/'configs/resolved.json').read_text())
    scale=CAL['b_'+cfg['constraint']]
    ff=pd.DataFrame(lines(loc/'feedback.jsonl'))
    ff=ff[ff['at']<=step].copy()
    ff['group']=group
    assert ff['at'].is_monotonic_increasing and ff['at'].is_unique
    ff['duration']=np.diff(ff['at'].to_numpy(),append=step+1)
    ff['physical_budget']=scale*ff.d_k
    ff['excess_physical']=scale*ff.violation
    f0=int(ff['at'].iloc[0])-200001
    assert x['n']==n==ff.duration.sum()+f0
    assert abs(ff.duration@ff.lambda_eff-x['sum_lam'])<1e-5
    assert int((ff.lambda_eff.gt(0)*ff.duration).sum())==x['active']
    assert int(ff.vehicles.iloc[-1])==mc['vehicles']
    diag=pd.DataFrame([dict(group=group,record=int(r['metrics']['actor_update_count']),
        vector_end=r['gradient_updates'],seconds=r['train_seconds'],**r['metrics'],**r['grad_diag']) for r in rows])
    assert diag.record.is_unique
    grad=pd.DataFrame(lines(loc/'safety_grad.jsonl'))
    grad=grad[grad.step<=step]
    joint=grad[grad.safety_vehicles.notna()]
    jt=joint[joint.grad_td.notna()]
    td=grad[grad.safety_vehicles.isna()]
    assert mc['updates']==len(joint) and mc['vehicles']==joint.safety_vehicles.sum()
    assert mc['actions']==joint.safety_actions.sum() and mc['positive']==joint.safety_positive.sum()
    frac=len(joint)/n
    def scaled(col):
        return frac*joint[col].mean()+(1-frac)*td[col].mean()
    def relative(col):
        return (frac*jt[col].mean()+(1-frac)*td[col].mean())
    eval_s=0
    for base in [ROOT/group, ROOT/'independent'/group, ROOT/'fresh'/group]:
        ev=base/'evaluations' if base==ROOT/group else base
        for f in ev.glob('*/default_actor.json'):
            if int(f.parent.name)>200000 and int(f.parent.name)<=step:
                eval_s+=json.loads(f.read_text())['elapsed_seconds']
    obs=dict(group=group,safety=cfg['constraint'],new_updates=n,
        train_seconds=end['train_seconds'],eval_sim_seconds=eval_s,
        shared_gpu_h=end['train_seconds']/3600,updates_s=n/end['train_seconds'],
        wall_s=(datetime.fromisoformat(end['timestamp'])-datetime.fromisoformat(cfg['start_time'])).total_seconds(),
        world_steps=end['total_world_steps']-old['total_world_steps'],
        car_transitions=end['agent_transitions']-old['agent_transitions'],
        replay_transitions=end['replay_committed_transitions']-old['replay_committed_transitions'],
        mc_updates=len(joint),mc_fraction=frac,lives=mc['vehicles'],actions=mc['actions'],
        short=mc['short'],first_accident=mc['first_accident'],any_event=mc['any_event'],positive=mc['positive'],
        td_only_probed=len(td),joint_probed=len(jt),joint_td=joint.weighted_td.mean(),joint_mc=joint.weighted_mc.mean(),
        joint_td_grad=jt.grad_td.mean(),joint_mc_grad=jt.grad_mc.mean(),joint_cos=jt['cos'].mean(),
        est_td_loss=scaled('weighted_td'),mc_loss=joint.weighted_mc.sum()/n,
        est_td_grad=relative('grad_td'),est_mc_grad=frac*jt.grad_mc.mean(),
        last_obs_P=ff.p_obs.iloc[-1],last_obs_Q=ff.q_obs.iloc[-1],target=ff.physical_budget.iloc[-1],
        pid_refreshes=len(ff),activation=x['active']/n,mean_lambda=x['sum_lam']/n,peak_lambda=x['peak'],
        exceedance=x['violations']/n,gap=x['sum_violation']/n,positive_gap=x['sum_excess']/n,
        gap_physical=scale*x['sum_violation']/n,positive_gap_physical=scale*x['sum_excess']/n,
        n_grad=len(diag),grad_active=(diag.g_C_actor>0).mean(),raw=diag.g_C_raw.mean(),
        normalized=diag.g_C_normalized.mean(),weighted=diag.g_C_weighted.mean(),effective=diag.g_C_actor.mean(),
        to_task=diag.ratio_to_task.median(),to_reward=diag.grad_ratio_rho_g.median(),
        cos_task=diag.cos_task_cost.mean(),cos_reward=diag.cos_gR_gC.mean(),
        task_conflict=(diag.cos_task_cost<0).mean(),fraction_clean_valid=diag.valid_pi_fraction.mean(),
        last_I=ff.I.iloc[-1],last_lambda_pid=ff.lambda_pid.iloc[-1],observed_overall_P=mc['any_event']/mc['vehicles'])
    obs['est_mc_to_td_norm_ratio']=obs['est_mc_grad']/obs['est_td_grad']
    return obs,ff,diag

def figures(s,fb,fleet):
    with plt.rc_context(THEME):
        fig,axs=plt.subplots(2,2,figsize=(10.2,5.95),sharex=True)
        for g,f in fb.groupby('group'):
            t=f['at']/1000
            for ax,col in zip(axs.flat,('q_obs','p_obs','lambda_eff','I')):
                ax.plot(t,f[col],label=g,lw=1.4,color=COLORS[g])
        x=np.array([200,300])
        for ax,k in zip(axs[0],('Q','P')):
            ax.plot(x,CAL['b_'+k]*(1-.5*(x-100)/4900),color='#344054',lw=1.3,ls='--',label='对应组预算')
        for ax,y in zip(axs.flat,('近期每车折扣成本（A/B 预算）','近期事故率（C/D 预算）','有效乘子','PID 积分项')):
            ax.set_ylabel(y)
            ax.grid(axis='y',color='#E6EBEF',lw=.7)
            ax.set_xticks([200,225,250,275,300])
        for ax in axs[1]: ax.set_xlabel('累计梯度更新（K）')
        axs[0,1].yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=5)
        fig.tight_layout(rect=(0,0,1,.935))
        save(fig,'09_pid')
        fig,axs=plt.subplots(1,3,figsize=(10.2,3.5))
        x=np.arange(4)
        for ax,series,y,fmt in zip(axs,[s.updates_s,s.shared_gpu_h,fleet.safe_success_rate],
                            ['正式更新 / 秒','单卡训练占用时长（小时）','300K 无事故到达率'],['.2f','.2f','.2%']):
            labels=list(s.index)
            bars=ax.bar(x,series,width=.63,color=[COLORS[g] for g in labels])
            ax.bar_label(bars,labels=[format(v,fmt) for v in series],padding=3,fontsize=9)
            ax.set_ylim(0,max(series)*1.17)
            ax.set_xticks(x,labels)
            ax.set_ylabel(y)
        axs[2].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        fig.tight_layout()
        save(fig,'13_compute')

def table(header,rows):
    return '\n'.join(['|'+header+'|','|'+'---|'*(header.count('|')+1)]+['|'+'|'.join(map(str,r))+'|' for r in rows])

def main():
    summary,feed,diag=zip(*(roll(g) for g in 'ABCD'))
    s=pd.DataFrame(summary).set_index('group')
    assert s.new_updates.sum()==400000 and (s.world_steps==100000).all()
    f=pd.concat(feed,ignore_index=True)
    d=pd.concat(diag,ignore_index=True)
    for name,df in [('telemetry',s.reset_index()),('feedback',f),('training_samples',d)]:
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
    l=pd.read_csv(ROOT/'learning_curve.csv')
    fleet=l[(l.scope=='all_agents')&(l.step==300000)].set_index('model').loc[list('ABCD')]
    figures(s,f,fleet)
    txt=['## 显式安全优化与训练开销',
         '近期窗口含 2,048 辆完整首生车。每批新完成车辆只触发一次反馈刷新。激活率、超预算率和乘子统计按实际更新次数计权，包含未刷新时沿用前值的更新。Δ 为实际反馈减当前预算，正部均值保留未超预算时的零值。末值 P、Q 为训练车辆统计，不能与固定验证集直接替换。']
    a=txt.append
    a(table('组|反馈次数|激活率|平均 λ_eff|峰值|末值 P|末值 Q|末预算（对应单位）|超预算率|Δ / 参考尺度|Δ 正部 / 参考尺度',
        ([g,r.pid_refreshes,f'{r.activation:.2%}',f'{r.mean_lambda:.4f}',f'{r.peak_lambda:.4f}',f'{r.last_obs_P:.2%}',f'{r.last_obs_Q:.4f}',f'{r.safety} {r.target:.4f}',f'{r.exceedance:.2%}',f'{r.gap:+.4f}',f'{r.positive_gap:.4f}'] for g,r in s.iterrows())))
    a('![真实反馈与乘子](figures/09_pid.png)')
    a('Actor 梯度在约每 2K 次更新及里程碑取样。下表依次为安全梯度范数均值、乘子加权后相对任务项及全部收益项的范数比中位数、与任务损失梯度的余弦均值及其小于零的比例。实际项已除以 1+λ_eff。任务和收益基于相同的 RunningScale。')
    a(table('组|样本|原量纲|归一化|乘 λ_eff|实际项|相对任务|相对收益|任务余弦|冲突率',
         ([g,r.n_grad,*[f'{v:.5f}' for v in (r.raw,r.normalized,r.weighted,r.effective)],f'{r.to_task:.2f}',f'{r.to_reward:.2f}',f'{r.cos_task:.3f}',f'{r.task_conflict:.1%}'] for g,r in s.iterrows())))
    a('### 真实完整轨迹监督的用量')
    a(table('组|首生车|不足三步|首步事故|有效动作|未来成本非零|联合更新|比例|联合 TD 损失|联合 MC 损失',
       ([g,r.lives,r.short,r.first_accident,r.actions,r.positive,r.mc_updates,f'{r.mc_fraction:.2%}',f'{r.joint_td:.4f}',f'{r.joint_mc:.4f}'] for g,r in s.iterrows())))
    a(table('组|仅 TD / 联合梯度样本|联合 TD 范数|联合 MC 范数|联合余弦|全程 TD 范数估计|全程 MC 范数估计|MC / TD',
      ([g,f'{r.td_only_probed} / {r.joint_probed}',*[f'{v:.4f}' for v in (r.joint_td_grad,r.joint_mc_grad,r.joint_cos,r.est_td_grad,r.est_mc_grad)],f'{r.est_mc_to_td_norm_ratio:.2%}'] for g,r in s.iterrows())))
    a('损失已含系数，联合损失统计覆盖全部联合更新。梯度在在线安全价值网络参数上分项求取，联合更新每 50 次及报告节点取样，仅 TD 在报告节点取样。按两类更新实际占比加权得到全程均值估计，未进行 MC 时该项贡献为零。该比值度量裁剪前梯度大小，无法分离 Adam 的最终位移。')
    a('### 正式训练资源')
    a(table('组|新增更新|世界步|全车动作|训练秒|更新/秒|训练卡时|闭环仿真秒|无事故到达',
       ([g,r.new_updates,r.world_steps,r.car_transitions,f'{r.train_seconds:.1f}',f'{r.updates_s:.2f}',f'{r.shared_gpu_h:.3f}',f'{r.eval_sim_seconds:.1f}',f'{fleet.loc[g,"safe_success_rate"]:.2%}'] for g,r in s.iterrows())))
    a(f'四组正式更新 {s.new_updates.sum():,} 次，训练计时共 {s.shared_gpu_h.sum():.3f} 卡时。单张 RTX PRO 6000 Blackwell 共享使用，训练计时包含采集和存档，扣除同步评估等待，不含分支初次加载、初始化拟合和离线探针。卡时按进程占用墙钟计，不能代表独占计算时间。闭环秒数为各分支新增四节点三套场景的评估计时之和。')
    a('![正式训练吞吐与成绩](figures/13_compute.png)')
    a('[训练统计](analysis/telemetry.csv) · [每次反馈](analysis/feedback.csv) · [实际梯度采样](analysis/training_samples.csv)')
    (ROOT/'reports/telemetry.md').write_text('\n\n'.join(txt)+'\n')
    print(s[['lives','mc_fraction','activation','mean_lambda','effective','updates_s']])

if __name__=='__main__': main()
