"""Common-random-number native forks, identical real state, all background LSTM states restored."""
from diag_env import *
sys.path.append(str(RUN.parent/'diagnose_world_model_critic'))
from planner_trace import trace, scores, terminal_q

VARIANTS=('speed_up','hold','brake','selected')
def candidate(state,name,seq_len=3):
    a=state['action']; sim=float(state['obs'][2])*100.
    sign=1. if sim>=0 else -1.
    seq=[]
    for _ in range(seq_len):
        long=.75*sign if name=='speed_up' else 0. if name=='hold' else -np.sign(sim)*min(.75,abs(sim)/.4) if name=='brake' else float(a[0])
        seq.append([long,float(a[1])]); sim+=.4*long
        if abs(sim)<1.e-6:sim=0.
    return np.array(seq,np.float32)

@torch.no_grad()
def run():
    ag=agent()
    shots=torch.load(RAW/'fork-states.pt',weights_only=False,map_location='cpu')
    n=len(shots); physical=[]; rounds=[]; states=[]; latent=[]; net=None
    scale=torch.from_numpy(np.maximum(np.load(RAW/'latent-scale.npy'),.01)).cuda()
    for g in range(0,n,16):
        real=shots[g:g+16]; m=len(real); group=real+[real[-1]]*(16-m)
        maps=[s['map_id'] for s in group]; bank=np.stack([s['obs'] for s in group])
        previous=torch.stack([s['previous'] for s in group],dim=1).cuda()
        first=np.array([s['t']==0 for s in group])
        trace_data=trace(ag,bank,first,previous.clone(),17003+g)
        qpair=trace_data['pair']; pair=torch.as_tensor(qpair,device='cuda')
        eps=torch.as_tensor(trace_data['eps'],device='cuda')
        z=ag.model.encode(torch.from_numpy(bank).cuda(),None)
        _,pi=ag.model.pi(z,None)
        for lane,s in enumerate(real):
            states.append(dict(map_id=s['map_id'],t=s['t'],stratum=s['stratum'],v=float(s['obs'][2]*100),
                first=bool(first[lane]),warm_start_absmax=float(previous[:,lane].abs().max()),
                mppi_long=s['action'][0],mppi_steer=s['action'][1],actor_mean_long=float(pi['mean'][lane,0]),
                actor_mean_steer=float(pi['mean'][lane,1]),prior_std_long=float(pi['log_std'][lane,0].exp()),
                prior_std_steer=float(pi['log_std'][lane,1].exp()),trace_long=trace_data['chosen'][lane,0],
                trace_scalar_max_delta=np.max(abs(trace_data['chosen'][lane]-trace_data['scalar'][lane])),
                selected_elite_rank=int(trace_data['elite_rank'][lane]),pair=str(qpair.tolist())))
            for epoch in range(6):
                acts=trace_data['bank'][lane,epoch]; vals=trace_data['bank_value'][lane,epoch]
                elite=acts[np.argsort(-vals,kind='stable')[:ag.cfg.num_elites]]
                names={'candidate':acts,'elite':elite,'prior':acts[:ag.cfg.num_pi_trajs]}
                for key,x in names.items():
                    rounds.append(dict(map_id=s['map_id'],round=epoch+1,group=key,n=len(x),long_mean=x[:,0].mean(),
                        long_sd=x[:,0].std(),steer_mean=x[:,1].mean(),steer_sd=x[:,1].std(),
                        negative=(x[:,0]<-.05).mean(),positive=(x[:,0]>.05).mean(),near_zero=(abs(x[:,0])<=.05).mean(),
                        saturated_long=(abs(x[:,0])>=.95).mean(),saturated_steer=(abs(x[:,1])>=.95).mean()))
        env=DiagnoseBatch(CFG['drive_validation_dir'],16,SEED,8,map_ids=maps,network=net,evaluation=True)
        net=env.network
        try:
            boot_values={}
            for name in VARIANTS:
                seq=np.stack([candidate(s,name) for s in group],axis=1)
                actions=torch.from_numpy(seq).cuda()
                allq=tm.two_hot_inv(ag.model.Q(z,actions[0],None,return_type='all'),ag.cfg).squeeze(-1).T.cpu().numpy()
                pred_r,pred_q,survive,pred_boot,pred_total,_=scores(ag,z,actions,eps,pair)
                pred_one=tm.two_hot_inv(ag.model.reward(z,actions[0],None),ag.cfg).flatten().cpu().numpy()
                zhat=z
                for aa in actions:zhat=ag.model.next(zhat,aa,None)
                for duration in ((1,) if name=='selected' else (1,3)):
                    for i,s in enumerate(group):env.restore_slot(i,s)
                    enable=np.arange(16)<m
                    # The first policy invocation was already made on the exact frozen source state.
                    prev=torch.stack([s['after'] for s in group],dim=1).cuda()
                    returns=np.zeros(16); near_return=np.zeros(16); counts=np.zeros(16,int)
                    collisions=np.zeros(16,bool);offs=np.zeros(16,bool); goals=np.zeros(16,bool)
                    early_coll=np.zeros(16,bool); early_off=np.zeros(16,bool); early_goal=np.zeros(16,bool)
                    h3obs=np.copy(bank); h3speed=np.zeros(16); mx_dist=np.zeros(16)
                    dstart=np.linalg.norm(bank[:,:2],axis=1)*200; real_r1=np.zeros(16)
                    for t in range(90):
                        if t:
                            torch.manual_seed(SEED+800000+g*101+t)
                            a=ag.act_batch(env.obs,np.zeros(16,bool),True,previous=prev)
                        else:a=np.copy(seq[0])
                        if t<duration:a=seq[t].copy()
                        nxt,rew,te,tr=env.step(a,enable)
                        counts+=enable
                        returns+=(.95**t)*rew*enable
                        collisions|=enable&(env.stats['event']==1);offs|=enable&(env.stats['event']==2);goals|=enable&te
                        if t==0:real_r1=rew.copy()
                        if t<3:
                            near_return+=(.95**t)*rew*enable;h3obs[enable]=nxt[enable]
                            h3speed[enable]=np.hypot(env.data[enable,env.targets[enable],12],env.data[enable,env.targets[enable],13])
                            mx_dist[enable]=dstart[enable]-env.stats['distance'][enable]
                            early_coll|=enable&(env.stats['event']==1);early_off|=enable&(env.stats['event']==2);early_goal|=enable&te
                        enable&=~(te|tr)
                        if not enable.any():break
                    zreal=ag.model.encode(torch.from_numpy(h3obs).cuda(),None)
                    _,qt=terminal_q(ag,zreal,eps,pair)
                    if duration==3:
                        boot_values[name]=(zhat.clone(),zreal.clone(),counts.copy())
                    for i,s in enumerate(real):
                        d=dict(map_id=s['map_id'],t=s['t'],stratum=s['stratum'],action=name,forced_steps=duration,
                            longitudinal=seq[0,i,0],steering=seq[0,i,1],initial_speed=abs(float(s['obs'][2]*100)),
                            direct_q=allq[i,qpair].mean(),q_ensemble_sd=allq[i].std(),
                            prior_long=states[g+i]['actor_mean_long'],head_i=int(qpair[0]),head_j=int(qpair[1]),
                            pred_first_reward=pred_one[i],real_first_reward=real_r1[i],pred_h3=float(pred_r[i]),
                            pred_terminal_q=float(pred_q[i]),pred_survival=float(survive[i]),pred_boot=float(pred_boot[i]),
                            model_score=float(pred_total[i]),real_h3=near_return[i],real_tail=returns[i]-near_return[i],
                            real_return=returns[i],true_latent_terminal_q=float(qt[i]),steps=counts[i],goal=goals[i],
                            collision=collisions[i],offroad=offs[i],short_collision=early_coll[i],short_offroad=early_off[i],
                            short_goal=early_goal[i],h3_speed=h3speed[i],h3_progress=mx_dist[i])
                        d.update({f'q{k}':v for k,v in enumerate(allq[i])})
                        physical.append(d)
                # The full original branch snapshots stay independent of all evaluations.
            p1,y1,c1=boot_values['speed_up'];p2,y2,c2=boot_values['brake']
            dp=(p1-p2)/scale;dy=(y1-y2)/scale
            cos=torch.nn.functional.cosine_similarity(dp,dy)
            for i,s in enumerate(real):
                if min(c1[i],c2[i])>=3:
                    latent.append(dict(map_id=s['map_id'],effect_true=float(dy[i].square().mean().sqrt()),
                        effect_pred=float(dp[i].square().mean().sqrt()),cosine=float(cos[i])))
        finally:env.close()
        print(f'Common-state forks {g+m}/{n}',flush=True)
    for fname,rows in (('state-values.csv',states),('search-rounds.csv',rounds),('real-branches.csv',physical),('action-latent-effects.csv',latent)):
        atomic_csv(RAW/fname,[jsonable(r) for r in rows])
if __name__=='__main__':run()
