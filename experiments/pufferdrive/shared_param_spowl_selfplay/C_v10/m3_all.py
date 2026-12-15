"""M3 appendix for completed branches. Reading logs and fixed-set summaries only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis/m3'
SPEC=json.loads((ROOT/'configs/experiment.json').read_text())
GROUPS=SPEC['training_order'][1:]
B=json.loads((ROOT/'shared/configs/calibration.json').read_text())['b_P']
W=SPEC['safety']['pid_vehicles']
assert W==2048 and B>0


def rows(group,name):
    return pd.DataFrame([json.loads(x) for x in (ROOT/group/f'logs/{name}.jsonl').read_text().splitlines()])


def collect(g):
    assert json.loads((ROOT/g/'logs/complete.json').read_text())['new_updates']==50000
    assert json.loads((ROOT/g/'configs/calibration.json').read_text())['b_P']==B
    e=pd.concat([rows(group,'episodes') for group in ('shared',g)],ignore_index=True)
    e['at']=e.world_steps-SPEC['warmup_world_steps']-SPEC['parallel_envs']+1
    assert e['at'].is_monotonic_increasing
    e['incident']=e.episode_cost.gt(0)
    e['safe_success']=e.success&~e.incident
    f=pd.concat([rows(group,'feedback') for group in ('shared',g)],ignore_index=True)
    fp=f[f['at']>250000]
    np.testing.assert_allclose(fp.feedback*B,fp.p_obs)
    np.testing.assert_allclose(e.incident.rolling(W).mean().iloc[fp.vehicles-1],fp.p_obs)
    fresh=e[e['at']>250000].groupby('at').incident.agg(['mean','size'])
    np.testing.assert_array_equal(fresh.index,fp['at'])
    np.testing.assert_allclose(fresh['mean'],fp.new_rate)
    np.testing.assert_array_equal(fresh['size'],fp.new_vehicles)
    m=rows(g,'m1')
    assert np.array_equal(m.step,np.arange(252000,300001,2000))
    records=[]
    for k in range(250000,300001,5000):
        d=f[f['at']<=k].iloc[-1]
        current=e[e['at'].between(k-4999,k)]
        w=e[e['at']<=k].tail(W)
        assert len(w)==W and abs(w.incident.mean()-d.p_obs)<1e-10
        row=dict(group=g,step=k,last_refresh=int(d['at']),fresh_count=len(current),fresh_rate=current.incident.mean(),
                 fresh_safe=current.safe_success.mean(),fresh_timeout=(~current.success).mean(),
                 physical_budget=d.d_k*B,physical_ema=d.ema_cost*B,mean_age_updates=d['at']-w['at'].mean(),
                 max_age_updates=d['at']-w['at'].min(),feedback_updates_5k=int(f['at'].between(k-4999,k).sum()))
        for key in ('p_obs','feedback','ema_cost','d_k','e','I','D','lambda_pid','beta','lambda_eff'):
            row[key]=d[key]
        u=m[m.step.between(k-4999,k)]
        row['n_grad']=len(u)
        for key in ('g_T','g_R','g_C','g_effective','g_explicit','g_CS','g_TL','cos_SL','adam_step'):
            row[key]=u[key].mean()
        row['g_sample_lambda_eff']=u.lambda_eff.mean()
        sub='shared' if k==250000 else g
        ev=json.loads((ROOT/sub/f'evaluations/{k}/default_actor.json').read_text())
        assert ev['cohort']=='fixed' and ev['step']==k and ev['group']==sub
        for name,band,n in [('all','all_agents',1802),('S','short_mid',1530),('L','long',272)]:
            a=ev[band]
            row.update({name+'_speed':a['average_speed'],name+'_incident':a['n_incident']/n,
                        name+'_safe':a['n_safe_success']/n,name+'_timeout':a['timeout_rate']})
        records.append(row)
    return pd.DataFrame(records)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.concat([collect(g) for g in GROUPS],ignore_index=True)
    d.to_csv(OUT/'all_branches_timeline.csv',index=False)
    lines=['### M3 补表　各分支的真实反馈与显式梯度','',
           '各组使用相同的 2,048 辆首生滚动窗口与相对预算调度。新增事故率按最后 5K 结束的首生车辆计算。积分与乘子取 300K 前最后一次反馈，梯度为最后 5K 内每 2K 记录的参数梯度范数均值。显式项计入实际目标尺度、乘子和共同分母。修正合量是相对仅保留共同分母的基础梯度之差，包含 G/W 的任务修正。','',
           '|组|新增车|新增事故|滚动事故|物理预算|EMA / d|积分|λ_PID|λ_eff|显式项|修正合量|固定长途速度 m/s|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for j in d[d.step==300000].itertuples():
        lines.append(f'|{j.group}|{j.fresh_count}|{j.fresh_rate:.2%}|{j.p_obs:.2%}|{j.physical_budget:.2%}|{j.ema_cost:.3f} / {j.d_k:.3f}|{j.I:.4f}|{j.lambda_pid:.4f}|{j.lambda_eff:.4f}|{j.g_explicit:.5f}|{j.g_effective:.5f}|{j.L_speed:.2f}|')
    lines.extend(['','A/C 继续运行 PID，使用共同分母，但显式安全梯度为零。B 在原始概率尺度上计算显式项。其余组对概率除以共同起点事故率。训练地图的前进速度随各组策略而异，各组滚动反馈涉及的车辆集合并不固定。表内训练差异为描述统计，性能对照见固定验证集配对结果。[完整时间对齐表](analysis/m3/all_branches_timeline.csv)包含各分支每 5K 的中短途及长途速度、安全到达与超时。',''])
    (ROOT/'reports/m3_all.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
