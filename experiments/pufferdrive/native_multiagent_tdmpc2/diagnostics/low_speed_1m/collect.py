"""Reproduce archived 1M validation, record controls and fork points; evaluate two traffic controls."""
import gzip
import csv
from diag_env import *
from validation import summarize

def choose_states():
    rows=json.loads((RUN/'evaluations/step-01000000.json').read_text())['scenarios']
    rng=np.random.default_rng(4701)
    groups={}
    for r in rows:
        if r['start_goal_distance']<2: k='inside'
        elif r['success']: k='driven_goal'
        elif r['collision_rate']:k='collision'
        elif r['offroad_rate']:k='offroad'
        else:k='clean_timeout'
        groups.setdefault(k,[]).append(r)
    samples={}
    quotas={'inside':3,'driven_goal':5,'collision':32,'offroad':24,'clean_timeout':32}
    for tag,lim in quotas.items():
        g=groups[tag]
        for j,index in enumerate(rng.choice(len(g),min(len(g),lim),replace=False)):
            row=g[index]; fraction=(0.,0.30,0.65,0.88)[j%4]
            t=int((row['episode_length']-1)*fraction)
            samples[row['map_id']]=(t,tag)
    return samples

def signed(vx,vy,h):
    return np.copysign(np.hypot(vx,vy),vx*np.cos(h)+vy*np.sin(h))

@torch.no_grad()
def collect():
    planner=agent()
    chosen=choose_states()
    network=None
    summaries={}
    for mode in ('td_fixed','td_sampled_background','ppo_fixed'):
        results=[]; snapshots=[]; ego=[]; bg=[]
        primary=(mode=='td_fixed')
        for offset in range(0,256,16):
            group=IDS[offset:offset+16]
            env=DiagnoseBatch(CFG['drive_validation_dir'],16,SEED,8,map_ids=group,network=network,
                              evaluation=True,bg_mode='sample' if mode=='td_sampled_background' else 'mean')
            network=env.network
            try:
                on=np.ones(16,bool)
                stats=Trips(env)
                prev=torch.zeros_like(planner.plan_mean)
                for t in range(env.max_steps):
                    before=prev.clone() if primary else None
                    torch.manual_seed(SEED+offset*1000+t)
                    a=env.ppo_targets() if mode=='ppo_fixed' else planner.act_batch(env.obs,stats.length==0,evaluation=True,previous=prev)
                    for i in np.flatnonzero(on):
                        m=group[i]
                        if primary and m in chosen and chosen[m][0]==t:
                            snap=env.capture_slot(i)
                            snap.update(t=t,stratum=chosen[m][1],previous=before[:,i].cpu().clone(),
                                        after=prev[:,i].cpu().clone(),action=a[i].copy(),offset=offset,lane=int(i))
                            snapshots.append(snap)
                    _,_,te,tr=env.step(a,on)
                    stats.observe(env,on)
                    for i in np.flatnonzero(on):
                        m=group[i]; k=env.targets[i]; n=env.layouts[i].active
                        z=env.data[i,k]; command=env.envs[i].actions[k]
                        sv0=signed(z[0],z[1],z[2]); sv1=signed(z[12],z[13],z[14])
                        # Physics before a terminal can zero the speed and respawn. Keep both speeds.
                        if primary:
                            ego.append([m,t,a[i,0],a[i,1],command[0],command[1],sv0,sv1,env.stats['speed'][i],
                                (sv1-sv0)/.1,(np.hypot(z[12]-z[0],z[13]-z[1]))/.1,z[3],z[4],z[15],z[16],
                                z[8],z[9],z[10],z[11],z[7],z[17],z[18],z[20],env.stats['distance'][i],
                                stats.origins[i]['start_goal_distance'],tr[i],stats.origins[i]['ppo_agents']])
                        for j in env.background[i]:
                            z=env.data[i,j]; act=env.envs[i].actions[j]
                            bg.append([m,t,j,z[5],np.hypot(z[12],z[13]),act[0],act[1],z[17],z[18],z[6]])
                    for i in np.flatnonzero(on&(te|tr)):
                        results.append(stats.result(env,i,te[i],tr[i]))
                    on&=~(te|tr)
                    if not on.any():break
            finally: env.close()
        results.sort(key=lambda r:IDS.index(r['map_id']))
        atomic_csv(RAW/f'{mode}-scenes.csv',results)
        if primary:
            np.savez_compressed(RAW/'ego.npz',values=np.array(ego,dtype=np.float64),
                names='map_id t a_long steer executed_long executed_steer signed_before signed_after native_speed measured_accel vector_accel x0 y0 x1 y1 lead_gap lead_speed near_dist near_closing stopped event reached reward distance start_distance trunc bg_count'.split())
            snapshots.sort(key=lambda s:s['map_id'])
            if len(snapshots)!=sum(1 for m in chosen):
                print('States changed from archived trajectories:',len(snapshots),len(chosen),flush=True)
            torch.save(snapshots,RAW/'fork-states.pt')
        np.savez_compressed(RAW/f'{mode}-background.npz',values=np.array(bg,dtype=np.float32),
              names='map_id t slot entity_type speed long steer event goal respawn_t'.split())
        summaries[mode]=summarize(results)
        output('traffic-conditions.json',summaries)
        print(mode,summaries[mode],flush=True)

if __name__=='__main__':collect()
