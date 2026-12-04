"""Score identical terminal steps at all available rollout depths and with current real observations."""
from context import *
from replay import read_state,desc

@torch.no_grad()
def predictions(ag,observations,actions):
    result={}
    for h in range(1,4):
        z=ag.model.encode(torch.from_numpy(observations[:,-h]).cuda(),None)
        ac=torch.from_numpy(actions[:,-h:]).cuda()
        for j in range(h-1):z=ag.model.next(z,ac[:,j],None)
        result[h]=tm.two_hot_inv(ag.model.reward(z,ac[:,-1],None),ag.cfg).flatten().cpu().numpy()
    return result

@torch.no_grad()
def run():
    a=agent();state=read_state(1_000_000);f=state['buffer']['_storage']['_storage']
    starts,lengths=np.array(state['episode_boundaries']).T
    cap=len(f['reward']); lo=max(0,state['total_replay_rows']-cap); ends=starts+lengths
    choices=ends-np.maximum(starts,lo)-3
    ends=ends[choices>0];choices=choices[choices>0];last=(ends-1)%cap
    tr=f['terminated'].numpy()[last]==1;goal_dist=f['initial_goal_distance'].numpy()[last]
    rew=f['reward'].numpy()[last]; clean=f['clean_goal'].numpy()[last]
    groups={'all_goals':tr,'outside_goals':tr&(goal_dist>=2),'outside_positive_goals':tr&(goal_dist>=2)&(rew>0),
            'outside_clean':tr&(goal_dist>=2)&clean,'far15_goals':tr&(goal_dist>=15),'far15_clean':tr&(goal_dist>=15)&clean}
    p={}
    for k,mask in groups.items():
        p[k]=dict(episodes=int(mask.sum()),per_window=float(np.mean(mask/choices)),per_reward_position=float(np.mean(mask/choices)/3),
                  unique_maps=0)
    with (RUN/'logs/episodes.jsonl').open('rb') as fo:rows=[json.loads(z) for z in fo.read(state['log_offsets']['episodes']).splitlines()]
    ep=f['episode'].numpy()[last]
    for k,mask in groups.items():
        p[k]['unique_maps']=len({rows[j]['map_id'] for j in ep[mask]})
    terminal=ends[groups['outside_goals']]-1
    pool=[]
    for j in range(0,len(terminal),128):
        ts=terminal[j:j+128]
        obs=f['obs'].numpy()[(ts[:,None]-np.array([3,2,1]))%cap]
        ac=f['action'].numpy()[(ts[:,None]-np.array([2,1,0]))%cap]
        predictions_by_depth=predictions(a,obs,ac)
        for idx,t in enumerate(ts):
            pool.append(dict(map_id=rows[int(f['episode'][t%cap])]['map_id'],replay_episode=int(f['episode'][t%cap]),
                 real=float(f['reward'][t%cap]),**{f'depth{h}':float(v[idx]) for h,v in predictions_by_depth.items()}))
    atomic_csv(RAW/'same-terminal-replay.csv',pool)
    archive=json.loads((RUN/'evaluations/step-01000000.json').read_text())['scenarios']
    by_id={r['map_id']:r for r in archive}
    network=None; hold=[]
    for offset in range(0,len(IDS),16):
        group=IDS[offset:offset+16]; wanted={i for i,m in enumerate(group) if by_id[m]['success'] and by_id[m]['start_goal_distance']>=2}
        if not wanted:continue
        on=np.ones(16,bool)
        env=MixedBatch(CFG['drive_validation_dir'],16,SEED,8,map_ids=group,network=network,evaluation=True);network=env.network
        prev=torch.zeros_like(a.plan_mean);obsseq=[];actseq=[]
        try:
            for t in range(env.max_steps):
                torch.manual_seed(SEED+offset*1000+t);act=a.act_batch(env.obs,np.full(16,t==0),True,previous=prev)
                obsseq.append(env.obs.copy());actseq.append(act.copy())
                _,r,te,tr=env.step(act,on)
                for i in np.flatnonzero(on&(te|tr)):
                    if i not in wanted:continue
                    if not te[i] or t+1!=by_id[group[i]]['episode_length']:raise ValueError(f'Fixed driving goal not reproduced on {group[i]} at {t+1} steps')
                    wanted.remove(i)
                    obs=np.stack(obsseq)[-3:,i][None];actions=np.stack(actseq)[-3:,i][None]
                    pred=predictions(a,obs,actions)
                    hold.append(dict(map_id=group[i],steps=t+1,real=float(r[i]),**{f'depth{h}':float(v[0]) for h,v in pred.items()}))
                on&=~(te|tr)
                if not wanted:break
        finally:env.close()
    atomic_csv(RAW/'same-terminal-validation.csv',hold)
    output('depth.json',dict(replay={k:desc([r[k] for r in pool]) for k in ('real','depth1','depth2','depth3')},
                heldout=hold, sampling=p))
    print('Identical terminal samples',len(pool),len(hold),flush=True)
if __name__=='__main__':run()
