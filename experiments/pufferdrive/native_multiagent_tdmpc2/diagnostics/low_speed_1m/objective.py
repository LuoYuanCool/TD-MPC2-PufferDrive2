"""Evaluate feasible driving and braking policies under the actual undiscounted and discounted rewards."""
from diag_env import *
from reward_depth import predictions
import pandas as pd

@torch.no_grad()
def run():
    learner=agent(False);net=None; trajectories=[]; terminal_examples=[]; gamma_values=(.95,.98,1.)
    frames=np.load(RAW/'ego.npz')
    td=pd.DataFrame(frames['values'],columns=frames['names'].tolist())
    archived=pd.read_csv(RAW/'td_fixed-scenes.csv').set_index('map_id')
    for m,g in td.groupby('map_id'):
        info=archived.loc[int(m)].to_dict()
        trajectories.append(dict(map_id=int(m),policy='td_mppi',success=info['success'],collision=info['collision_rate'],
            offroad=info['offroad_rate'],d0=info['start_goal_distance'],length=len(g),speed=info['average_speed'],
            **{'g'+str(ga):np.sum(ga**g.t*g.reward) for ga in gamma_values}))
    for policy in ('ppo','stop'):
        for offset in range(0,256,16):
            group=IDS[offset:offset+16]
            e=DiagnoseBatch(CFG['drive_validation_dir'],16,SEED,8,map_ids=group,network=net,evaluation=True)
            net=e.network; on=np.ones(16,bool);metrics=Trips(e); history_o=[];history_a=[]; discounted=np.zeros((16,3))
            try:
                for t in range(90):
                    if policy=='ppo':
                        act=e.ppo_targets()
                    else:
                        longitudinal=np.clip(-e.obs[:,2]*100/.4,-1,1)
                        act=np.column_stack([longitudinal,np.zeros(16,np.float32)])
                    history_o.append(e.obs.copy());history_a.append(act.copy())
                    _,r,te,tr=e.step(act,on);metrics.observe(e,on)
                    discounted+=on[:,None]*r[:,None]*(np.array(gamma_values)**t)
                    for i in np.flatnonzero(on&(te|tr)):
                        row=metrics.result(e,i,te[i],tr[i])
                        trajectories.append(dict(map_id=group[i],policy=policy,success=row['success'],collision=row['collision_rate'],
                             offroad=row['offroad_rate'],d0=row['start_goal_distance'],length=t+1,speed=row['average_speed'],
                             **{'g'+str(ga):v for ga,v in zip(gamma_values,discounted[i])}))
                        if policy=='ppo' and te[i] and row['start_goal_distance']>=2 and t>=2:
                            obs=np.stack(history_o[-3:])[:,i][None]
                            ac=np.stack(history_a[-3:])[:,i][None]
                            p=predictions(learner,obs,ac)
                            terminal_examples.append(dict(map_id=group[i],d0=row['start_goal_distance'],steps=t+1,real=r[i],
                                       **{f'depth{h}':v[0] for h,v in p.items()}))
                    on&=~(te|tr)
                    if not on.any():break
            finally:e.close()
    atomic_csv(RAW/'policy-objectives.csv',[jsonable(r) for r in trajectories])
    atomic_csv(RAW/'ppo-terminal-predictions.csv',[jsonable(r) for r in terminal_examples])
    print('True objectives for three target policies, held-out driven PPO goal steps',len(terminal_examples),flush=True)
if __name__=='__main__':run()
