"""Summarize the objective, checkpoint and planner controls with per-map paired intervals."""
import json
import numpy as np
import pandas as pd
from behavior import RAW,RUN,array,write

def paired(delta):
    x=np.asarray(delta,dtype=float)
    rng=np.random.default_rng(1917)
    boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    return dict(n=len(x),mean=x.mean(),median=np.median(x),ci=np.quantile(boot,[.025,.975]),positive=(x>1e-6).sum(),
          negative=(x< -1e-6).sum(),ties=(abs(x)<=1e-6).sum())
def run():
    rows=pd.read_csv(RAW/'policy-objectives.csv')
    obj={}
    for group,d in [('all',rows),('outside',rows[rows.d0>=2]),('far15',rows[rows.d0>=15])]:
        p=d.pivot(index='map_id',columns='policy')
        detail={}
        for ga in ('g0.95','g0.98','g1.0'):
            v=p[ga]
            detail[ga]=dict(values=v.mean().to_dict(),ppo_minus_td=paired(v.ppo-v.td_mppi),
               stop_minus_td=paired(v.stop-v.td_mppi),ppo_minus_stop=paired(v.ppo-v.stop))
        obj[group]=dict(n=len(p),ratings=detail,successes=p.success.sum().to_dict(),
               mean_speed=p.speed.mean().to_dict(),collisions=p.collision.mean().to_dict(),offroad=p.offroad.mean().to_dict())
    s=pd.read_csv(RAW/'td_fixed-scenes.csv').set_index('map_id').sort_index()
    d5=pd.read_csv(RAW/'500k-scenes.csv').set_index('map_id').sort_index()
    archive=pd.read_csv(RUN/'evaluations/step-00500000.csv').set_index('map_id').sort_index()
    epoch=dict(speed_change=paired(s.average_speed-d5.average_speed),
        outside=paired((s.average_speed-d5.average_speed)[s.start_goal_distance>=2]),
        new_success=int((s.success&~d5.success).sum()),lost_success=int((~s.success&d5.success).sum()),
        max_500k_metric_diff=max((d5[k].astype(float)-archive[k].astype(float)).abs().max() for k in ('average_speed','episode_reward','success','collision_rate','offroad_rate','timeout_rate','route_completion')))
    for step,frame in [('500k',array('500k-ego.npz')),('1m',array('ego.npz'))]:
        f=frame[frame.map_id.isin(s.index[s.start_goal_distance>=2])]
        epoch[step]=dict(all_long_mean=f.a_long.mean(),first_long_mean=f.loc[f.t==0,'a_long'].mean(),
             moving_forward_brake=(f.loc[f.signed_before>.5,'a_long']<-.05).mean(),low_speed=(f.signed_before.abs()<1).mean())
    fixed=pd.read_csv(RAW/'td_fixed-scenes.csv').set_index('map_id').sort_index()
    traffic={}
    for policy in ('td_sampled_background','ppo_fixed'):
        other=pd.read_csv(RAW/(policy+'-scenes.csv')).set_index('map_id').sort_index()
        traffic[policy]={k:paired(other[k].astype(float)-fixed[k].astype(float)) for k in ('success','collision_rate','average_speed','episode_reward')}
    pc=pd.read_csv(RAW/'planner-first-action-control.csv').pivot(index='map_id',columns='policy')
    pp=pd.read_csv(RAW/'planner-precision.csv')
    precision={p:{'random_action_max':v.first_noise_action_maxdiff.max(),'elite_overlap':v.first_elite_overlap.mean(),
          'score_mae':v.first_score_mae.mean(),'action_delta':v.selected_delta.mean(),'b1_max_diff':v.batch1_delta.max()} for p,v in pp.groupby('precision')}
    scalar=dict(precision=precision,scalar_minus_batch=paired(pc.real_return.scalar-pc.real_return.chosen),
                prior_minus_batch=paired(pc.real_return.actor-pc.real_return.chosen),success=pc.goal.sum().to_dict())
    ppo=pd.read_csv(RAW/'ppo-terminal-predictions.csv')
    goal={f'depth{i}':dict(mean=ppo[f'depth{i}'].mean(),called=int((ppo[f'depth{i}']>.125).sum()),near_zero=(abs(ppo[f'depth{i}'])<.02).mean()) for i in (1,2,3)}
    goal.update(n=len(ppo),real_mean=ppo.real.mean(),far15=int((ppo.d0>=15).sum()))
    write('controls-summary.json',dict(objectives=obj,epochs=epoch,traffic=traffic,parity=scalar,expert_goal_test=goal))
if __name__=='__main__':run()
