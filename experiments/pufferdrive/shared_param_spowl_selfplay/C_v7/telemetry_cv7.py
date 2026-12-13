"""Training cost and actor/task diagnostics from committed C_v7 logs. No simulator imports."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
GROUPS='DCBARS'

def read(p):
    return json.loads(p.read_text())

def series():
    traces, supervision, costs, probes=[],[],[],[]
    for name in GROUPS:
        folder=ROOT/name
        log=folder/'logs/training.jsonl'
        if not log.is_file():
            continue
        for line in log.read_text().splitlines():
            if not line.endswith('}'):
                continue
            row=json.loads(line)
            k=row['gradient_updates']
            obs=dict(group=name,step=k,train_seconds=row['train_seconds'],world_steps=row['total_world_steps'],
                     agent_transitions=row['agent_transitions'],new_updates=row['new_updates'],
                     unique_maps=row['map_sampling']['unique_maps'],**row['metrics'],**row['grad_diag'])
            obs['dynamic_cost']=row['empirical']['c_emp'] if k%50000==0 or k==16 else np.nan
            traces.append(obs)
            if row['supervision']:
                supervision.append(dict(group=name,step=k,**row['supervision']))
        f=folder/'logs/complete.json'
        if not f.exists():
            continue
        last=read(f)
        if last['supervision'] and last['supervision']['pending_vehicles']:
            raise RuntimeError('Pending direct supervision at end of '+name)
        cfg=read(folder/'configs/resolved.json')
        base=last['initial_counts']
        total=last['new_updates']
        work=last['train_seconds']
        costs.append(dict(group=name,stop=last['gradient_updates'],updates=total,
            world_steps=total+(0 if base else cfg['warmup_world_steps']),
            all_agent_steps=last['agent_transitions']-base.get('agent_transitions',0),
            policy_agent_steps=last['training_agent_transitions']-base.get('training_agent_transitions',0),
            first_life_writes=last['replay_committed_transitions']-base.get('replay_committed_transitions',0),
            params=cfg['runtime']['trainable_parameters'],task_params=cfg['runtime']['task_parameters'],
            seconds=work,updates_per_second=total/work,
            d100k=read((ROOT.parent/'C_v6/Global' if base else folder)/'configs/cost_budget_100k.json')['c_emp'],start=cfg['start_time'],end=last['timestamp']))
        if not last['supervision']:
            continue
        tg=pd.read_json(folder/'logs/task_grad.jsonl',lines=True)
        for step in (100000,200000,300000):
            if step>last['gradient_updates']:
                continue
            s=next(z for z in reversed(supervision) if z['group']==name and z['step']==step)
            if name in ('C','D'):
                assert s['supervised_vehicles']==s['formal_completed_vehicles'] and s['pending_vehicles']==0
            joint=tg[tg.joint & (tg.step<=step)]
            td=tg[~tg.joint & (tg.step<=step)]
            f=s['supervised_update_fraction']
            pred=(1-f)*td.grad_td.mean()+(f*joint.grad_td.mean() if f else 0)
            out=f*joint.grad_outcome.mean() if f else 0.
            probes.append(dict(**s,joint_n=len(joint),td_only_n=len(td),td_only=td.grad_td.mean(),
                    joint_td=joint.grad_td.mean(),joint_out=joint.grad_outcome.mean(),cos=joint.cos.mean(),
                    mean_weight_out=.5*f,estimated_norm_td=pred,estimated_norm_out=out,
                    outcome_norm_fraction=out/(out+pred) if out+pred>0 else np.nan))
    train=pd.DataFrame(traces)
    train.to_csv(OUT/'training_series.csv',index=False)
    pd.DataFrame(supervision).to_csv(OUT/'supervision_series.csv',index=False)
    if not probes or not costs:
        return
    pd.DataFrame(probes).to_csv(OUT/'supervision.csv',index=False)
    pd.DataFrame(costs).to_csv(OUT/'training_cost.csv',index=False)
    windows=[]
    for g,df in train.groupby('group'):
        for hi in range(50000,int(df.step.max())+1,50000):
            frame=df[(df.step>hi-50000)&(df.step<=hi)&(df.step>16)]
            if frame.empty:
                continue
            v=frame.iloc[-1]
            m=frame.median(numeric_only=True)
            w=dict(group=g,step=hi,observations=len(frame),budget=v.d_k if hi>100000 else v.dynamic_cost if hi==100000 else None,
                empirical=v.dynamic_cost,lambda_nonzero=(frame.lambda_eff>0).mean(),cos_negative=(frame.cos_drive_task<0).mean() if g in 'ABCD' else None,
                lambda_max=frame.lambda_eff.max(),safety_ratio_max=frame.grad_ratio_rho_g.max())
            for k in ('total_loss','value_loss','task_td','pi_scale','pi_entropy','q_drive','q_total','m_sg','clean_m_sg','p_safe',
                      'g_drive','g_task','cos_drive_task','g_R','g_C_raw','g_C_weighted','grad_ratio_rho_g','cos_gR_gC',
                      'cost_batch','ema_cost','lambda_pid','lambda_eff','lambda_eff_scheduled'):
                w[k]=m.get(k,np.nan)
            windows.append(w)
    pd.DataFrame(windows).to_csv(OUT/'training_windows.csv',index=False)

if __name__=='__main__':
    series()
