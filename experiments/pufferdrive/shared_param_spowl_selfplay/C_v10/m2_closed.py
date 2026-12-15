"""First-life effects of a single temporary policy optimization step, not new online runs."""
import argparse
import json
from time import monotonic
import numpy as np
import pandas as pd
import torch

from evaluate import ROOT, setup, load_agent, folder, EVAL_SEED, VAL_MAP_IDS_PATH, atomic_write_json, _rollout
from driving_stats import hist, read, save, draws_for
from common_sp import atomic_write_text

STEPS=(260000,280000,300000)
OUT=ROOT/'analysis/m2_closed'
OUT.mkdir(parents=True,exist_ok=True)
METRICS=['safe_success','incident','dnf','success','timeout','collision','offroad','route_completion',
         'average_speed','progress_m','progress_mps','action_l2','action_long_delta','action_steer_delta',
         'first_l2','first_long_delta','first_steer_delta','end_goal_distance','ddr_v4_return']


def paired(d,ref):
    hist.paired_inputs(d,ref,background=True)
    rows=[]
    for band in ('all','<100','≥100'):
        v=hist.dist(d,band)
        u=hist.dist(ref,band)
        delta=v[METRICS].to_numpy(float)-u[METRICS].to_numpy(float)
        delta[:,:8]*=100.
        ids,w=draws_for(u)
        z=np.zeros((len(ids),len(METRICS)+1))
        np.add.at(z,ids.get_indexer(v.index.get_level_values(0)),np.column_stack((delta,np.ones(len(v)))))
        s=w@z
        effects=s[:,:-1]/s[:,-1:]
        q=np.quantile(effects[1:],[.025,.975],axis=0)
        row=dict(band=band,scenes=len(ids),n=len(v),n_safe=int(v.safe_success.sum()),
                 n_incident=int(v.incident.sum()),n_dnf=int(v.dnf.sum()),
                 n_saved=int((v.safe_success&~u.safe_success).sum()),n_lost=int((~v.safe_success&u.safe_success).sum()),
                 avoided=int((~v.incident&u.incident).sum()),introduced=int((v.incident&~u.incident).sum()),
                 added_clean_timeout=int((v.dnf&~u.dnf).sum()),removed_clean_timeout=int((~v.dnf&u.dnf).sum()))
        for i,k in enumerate(METRICS):
            row.update({k+'_delta':effects[0,i],k+'_low':q[0,i],k+'_high':q[1,i]})
        rows.append(row)
    return rows


def actions_of(step):
    path=folder('R',step,'fixed',ROOT/'artifacts')/'m2_actions.npz'
    with np.load(path) as a:
        start=np.flatnonzero(a['tick']==0)
        s,t,act=a['scenario_id'],a['track_id'],a['action']
        result={(s[i],t[i]):act[i:j] for i,j in zip(start,np.r_[start[1:],len(act)])}
    if len(result)!=1802:
        raise ValueError(f'Incomplete formal R control actions {path}')
    return result


def enrich(df):
    df['progress_m']=df.start_goal_distance-df.end_goal_distance
    df['progress_mps']=df.progress_m/(.1*df.episode_length)
    return df


def evaluate(step):
    start=monotonic()
    setup(f'C_v10/M2/{step}')
    agent,cfg=load_agent('R',step)
    variants=torch.load(ROOT/f'artifacts/m2/{step}.pt',map_location='cpu',weights_only=False)
    maps=json.loads(VAL_MAP_IDS_PATH.read_text())
    if set(variants)!={'U1','U2','U3'}:
        raise ValueError('Expected exactly U1, U2, U3 temporary Actor states')
    original=actions_of(step)
    ref=enrich(read('R',step))
    assert set(ref.index)==set(original)
    ref['paired_ticks']=ref.episode_length
    for k in METRICS[11:17]:
        ref[k]=0.
    outputs=[]
    world=0
    transitions=0
    for tag in ('U0','U1','U2','U3'):
        if tag=='U0':
            d=ref
        else:
            agent.model._pi.load_state_dict(variants[tag],strict=True)
            agent.model.eval()
            _,rows,records=_rollout(agent,cfg,maps,None,True)
            for row,rec in zip(rows,records):
                key=(row['scenario_id'],row['track_id'])
                actions=original[key]
                n=min(len(actions),len(rec['action']))
                diff=(rec['action'][:n]-actions[:n]).astype(float)
                row.update(paired_ticks=n,action_l2=np.linalg.norm(diff,axis=1).mean(),
                    action_long_delta=diff[:,0].mean(),action_steer_delta=diff[:,1].mean(),
                    first_l2=np.linalg.norm(diff[0]),first_long_delta=diff[0,0],first_steer_delta=diff[0,1])
            del records
            d=enrich(pd.DataFrame(rows).set_index(hist.KEY,verify_integrity=True).sort_index())
            world+=int(d.groupby(level=0).episode_length.max().sum())
            transitions+=int(d.episode_length.sum())
        save(d[['map_id','is_target','start_goal_distance','episode_length','paired_ticks',*METRICS]].reset_index(),
             OUT/f'{step}_{tag}.csv')
        for row in paired(d,ref):
            outputs.append(dict(step=step,variant=tag,**row))
            if row['band']=='all':
                print(step,tag,'safe',row['n_safe'],'avoided / introduced',row['avoided'],row['introduced'],
                      'L2',row['action_l2_delta'],flush=True)
    save(pd.DataFrame(outputs),OUT/f'{step}.csv')
    atomic_write_json(OUT/f'{step}.json',dict(elapsed_seconds=monotonic()-start,control='official R',
        eval_seed=EVAL_SEED,temporary_world_steps=world,temporary_first_life_steps=transitions))


def report():
    d=pd.concat([pd.read_csv(OUT/f'{k}.csv') for k in STEPS],ignore_index=True)
    save(d,OUT/'paired.csv')
    lines=['### M2 的原生驾驶验证',
        '共同更新前状态只改变一次 Actor 更新。U0 使用实际 R 权重与正式评估，U1 去除中短途显式安全项，'
        'U2 使用单向梯度投影，U3 仅缩小对应的安全梯度。各车均使用同一临时版本进行自博弈。'
        '每格变化都相对本节点 U0，按全体车辆或长途车辆所属场景聚类配对抽样 20,000 次。'
        '有效推进取起点与终点余距之差，允许为负。动作 L2 仅在同车共同存活的时刻计算，先车内平均再车间平均，'
        '包括前序动作造成的状态分叉。首动作差单列，两个版本的初始物理状态一致。']
    def ci(r,k,digits=3):
        return f'{r[k+"_delta"]:+.{digits}f} [{r[k+"_low"]:+.{digits}f}, {r[k+"_high"]:+.{digits}f}]'
    cosine={r['step']:r['cos'] for r in (json.loads(line) for line in (ROOT/'R/logs/m2.jsonl').read_text().splitlines())}
    lines.append('三个预设更新的安全与长途任务梯度余弦分别为 '+
                 '、'.join(f'{t//1000}K {cosine[t]:+.4f}' for t in STEPS)+
                 '。余弦非负时不执行投影，U2、U3 与 U0 同步，不能把这些节点的零变化当成有修正时无效的证据。')
    for band,title in [('all','全车'),('≥100','长途')]:
        parts=[f'|{title} K|策略|安全到达|避免 / 新增事故|无事故超时|安全到达差 pp|速度差 m/s|有效推进差 m|完成度差 pp|首动作 L2|共同帧动作 L2|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for _,r in d[d.band.eq(band)].iterrows():
            stats=[ci(r,k) for k in ('safe_success','average_speed','progress_m','route_completion')]
            parts.append('|'+ '|'.join([str(int(r.step)//1000),r.variant,str(int(r.n_safe)),
                f'{int(r.avoided)} / {int(r.introduced)}',str(int(r.n_dnf)),*(stats if r.variant!='U0' else ['基准']*4),
                f'{r.first_l2_delta:.6f}',f'{r.action_l2_delta:.6f}'])+'|')
        lines.append('\n'.join(parts))
    c=d[(d.band=='all')&(d.variant=='U2')]
    lines.append(f'U2 相对 U0 在 260K、280K、300K 分别净增安全到达 {", ".join(f"{int(x):+d}" for x in c.n_saved-c.n_lost)} 辆。'
                 '这些是三个冻结模型的一次参数更新结果，不能据此推断连续 50K 投影训练的累积效应。'
                 '完整三层区间及逐车表见 [M2 闭环](analysis/m2_closed/paired.csv)。')
    atomic_write_text(ROOT/'reports/m2_closed.md','\n\n'.join(lines)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--step',type=int,choices=STEPS)
    args=cli.parse_args()
    if args.step:
        evaluate(args.step)
    else:
        report()
