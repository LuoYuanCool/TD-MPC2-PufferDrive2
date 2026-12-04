from context import *
from collections import Counter
from statistics import median
def read_state(step):
    return torch.load(RUN/f'checkpoints/resume/step-{step:08d}.pt',mmap=True,weights_only=False,map_location='cpu')

def desc(x):
    x=np.asarray(x)
    if not len(x):return {'n':0}
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std()),q=np.quantile(x,[0,.1,.25,.5,.75,.9,1]))

def dist(a):
    return dict(long=desc(a[:,0]),steer=desc(a[:,1]),long_below_minus_half=pct(a[:,0]<-.5),
                long_above_half=pct(a[:,0]>.5),near_zero=pct(abs(a[:,0])<.05),saturation=np.mean(abs(a)>.95,0))

def record_reward(x):
    return dict(n=len(x),pos=int((x>0).sum()),zero=int((x==0).sum()),neg=int((x<0).sum()),mean=float(x.mean()))

def episode_stats(rows):
    d={}
    for label,mask in dict(all=lambda r:1,goal=lambda r:r['success'],outside_goal=lambda r:r['success'] and r['start_goal_distance']>=2,
        outside_clean_goal=lambda r:r['success'] and r['start_goal_distance']>=2 and not (r['offroad_rate'] or r['collision_rate']),
        collision=lambda r:r['collision_rate'],offroad=lambda r:r['offroad_rate'],dnf=lambda r:r['dnf_rate'],
        native_timeout=lambda r:r['timeout_rate'],map_boundary=lambda r:r['outer_map_replacement']).items():
        subset=[r for r in rows if mask(r)]
        d[label]=desc([r['episode_length'] for r in subset])
        if subset:
            d[label].update(maps=len({r['map_id'] for r in subset}),mean_return=np.mean([r['episode_reward'] for r in subset]),
                            mean_goal_discount=np.mean([.95**(r['episode_length']-1) for r in subset]))
    return d

def exact(a,b,episodes):
    arrays={k:[] for k in ('reward','action','event','terminated','truncated')}
    boundary=0
    for state in (a,b):
        st=state['buffer']['_storage']['_storage']; n=len(st['reward'])
        ids=np.arange(boundary,state['total_replay_rows'])%n
        usable=ids[np.isfinite(st['reward'].numpy()[ids])]
        for k in arrays: arrays[k].append(st[k].numpy()[usable])
        boundary=state['total_replay_rows']
    partial=b['collector']
    names={'reward':'rewards','action':'actions','event':'event','terminated':'term','truncated':'trunc'}
    for slot,n in enumerate(partial['trips']['length']):
        for k in arrays:arrays[k].append(partial['arrays'][names[k]][slot,1:n+1].copy())
    x={k:np.concatenate(v) for k,v in arrays.items()}
    if len(x['reward'])!=1_000_000: raise ValueError('The two replay rings and partial lanes must cover exactly 1M transitions')
    r,e,t,tr=x['reward'],x['event'],x['terminated'].astype(bool),x['truncated']
    categories={}
    for key,mask in [('all',np.ones(len(e),bool)),('ordinary',(e==0)&~t),('collision',(e==1)&~t),
                     ('offroad',(e==2)&~t),('goal',t)]:
        categories[key]=record_reward(r[mask])
    rng=np.random.default_rng(1);rng.integers(10000,size=16)
    seedacts=np.concatenate([rng.uniform(-1,1,(16,2)).astype(np.float32)[:8] for _ in range(125)])
    return dict(reward=categories,all_actions=dist(x['action']),warm_actions=dist(seedacts),terminations=int(t.sum()),
                trunc_only=int((tr&~t).sum()),term_and_trunc=int((t&tr).sum()),terms_with_event=int((t&(e!=0)).sum()),
                completed_episodes=episode_stats(episodes),warmup=episode_stats([z for z in episodes if z['ego_steps']<=1000]))

@torch.inference_mode()
def world(b,episodes):
    rng=np.random.default_rng(9182)
    learner=agent(False);net=learner.model;cfg=learner.cfg
    st=b['buffer']['_storage']['_storage']; f={k:st[k].numpy() for k in ('obs','action','reward','terminated','truncated','event','episode','initial_goal_distance')}
    cap=len(f['reward']);stop=b['total_replay_rows']; lo=max(0,stop-cap)
    logical=np.arange(lo,stop); curr=logical%cap
    valid=np.isfinite(f['reward'][curr]); trans=curr[valid]
    rows={r['replay_episode']:r for r in episodes}
    ids={int(k) for k in np.unique(f['episode'][trans])}
    inventory=episode_stats([rows[k] for k in sorted(ids)])
    starts,lengths=np.array(b['episode_boundaries']).T
    ends=starts+lengths
    starts=np.maximum(starts,lo)
    eligible=ends-starts-cfg.horizon>0
    choices=(ends-starts-cfg.horizon)[eligible]
    epids=f['episode'][(ends[eligible]-1)%cap]
    flags=np.array([bool(rows[int(k)]['success']) and rows[int(k)]['start_goal_distance']>=2 for k in epids])
    clean=np.array([not(rows[int(k)]['collision_rate'] or rows[int(k)]['offroad_rate']) for k in epids])
    any_goal=np.array([bool(rows[int(k)]['success']) for k in epids])
    replay=dict(rows=min(stop,cap),transitions=len(trans),episodes=len(ids),inventory=inventory,reward=record_reward(f['reward'][trans]),
                eligible_episodes=len(epids),eligible_outside_goal=int(flags.sum()),eligible_outside_clean_goal=int((flags&clean).sum()),
                outside_positive_window_probability=float((flags/choices).mean()),
                any_positive_window_probability=float((any_goal/choices).mean()),
                outside_episode_draw_fraction=flags.mean())
    cal=rng.choice(trans,size=10240,replace=False)
    zcal=torch.cat([net.encode(torch.from_numpy(f['obs'][j]).cuda(),None).cpu() for j in np.array_split(cal,20)]).numpy()
    sd=zcal.std(0); norm=torch.from_numpy(np.maximum(sd,.01)).cuda()
    np.save(RAW/'latent-scale.npy',sd)
    cov=np.cov(zcal.T);ev=np.linalg.eigvalsh(cov).clip(0);w=ev/ev.sum()
    latent=dict(sd=desc(sd),below_001=int(np.sum(sd<.01)),effective_rank=np.exp(-(w*np.log(w+1e-15)).sum()),
                participation_ratio=1/(w*w).sum(),max_variance_fraction=w.max())
    def measures(v):
        if len(v)==0:return {'n':0}
        pred,truth,loss,base,ignore=v.T
        return dict(n=len(v),nrmse=np.sqrt(loss.mean()),ratio=np.sqrt(loss.mean()/max(1e-15,base.mean())),
                    zero_action_ratio=np.sqrt(loss.mean()/max(1e-15,ignore.mean())),reward_true=truth.mean(),reward_pred=pred.mean(),
                    reward_mae=np.abs(pred-truth).mean(),reward_rmse=np.sqrt(np.mean((pred-truth)**2)),reward_corr=corr(pred,truth),
                    pred_goal=(pred>.125).mean(),pred_hazard=(pred<-.25).mean(),near_zero_pred=(abs(pred)<.02).mean())
    result={}
    for h in (1,2,3):
        cand=logical[:-h]
        a0=cand%cap; an=(cand+h)%cap
        ok=f['episode'][a0]==f['episode'][an]
        cand=cand[ok]
        base=rng.choice(cand,size=32768,replace=False)
        final=(cand+h)%cap
        outside=f['initial_goal_distance'][final]>=2
        groups={'outside_goal':(f['terminated'][final]==1)&outside,'inside_goal':(f['terminated'][final]==1)&~outside,
                'collision':f['event'][final]==1,'offroad':f['event'][final]==2}
        def evaluate_indices(indices):
            out=[]; extra=[]
            for j in range(0,len(indices),512):
                seq=indices[j:j+512];i=seq%cap;dst=(seq+h)%cap; raw=f['obs'][i]
                z0=net.encode(torch.from_numpy(raw).cuda(),None)
                last=net.encode(torch.from_numpy(f['obs'][dst]).cuda(),None)
                z=z0;zn=z0
                for k in range(1,h+1):
                    act=torch.from_numpy(f['action'][(seq+k)%cap]).cuda()
                    if k==h:pred=tm.two_hot_inv(net.reward(z,act,None),cfg).flatten()
                    z=net.next(z,act,None);zn=net.next(zn,torch.zeros_like(act),None)
                truth=torch.from_numpy(f['reward'][dst]).cuda()
                errs=[((y-last)/norm).square().mean(-1) for y in (z,z0,zn)]
                out.append(torch.stack([pred,truth,*errs],dim=1).cpu().numpy())
                cars=raw[:,8:8+31*7].reshape(-1,31,7)
                x=cars[:,:,0]*50;y=cars[:,:,1]*50; near=x*x+y*y
                vx=cars[:,:,6]*100*cars[:,:,4]-raw[:,2,None]*100; vy=cars[:,:,6]*100*cars[:,:,5]
                close=((cars[:,:,2]>0)&(near<100)&(x*vx+y*vy<-.1)).any(1)
                acts=f['action'][(seq+1)%cap]
                extra.append(np.column_stack((acts,close,f['event'][dst],f['terminated'][dst])))
            return (np.concatenate(out),np.concatenate(extra)) if out else (np.empty((0,5)),np.empty((0,5)))
        val,features=evaluate_indices(base)
        result[h]={'uniform':measures(val)}
        for label,mask in dict(accelerate=features[:,0]>.5,brake_command=features[:,0]<-.5,
             strong_steer=abs(features[:,1])>.5,near_closing=features[:,2]>0,
             ordinary=(features[:,3]==0)&(features[:,4]==0)).items():
            result[h][label]=measures(val[mask])
        for label,mask in groups.items():
            choice=cand[mask]
            if len(choice)>4096:choice=rng.choice(choice,4096,replace=False)
            v,_=evaluate_indices(choice);result[h][label]=measures(v)
        np.savez_compressed(RAW/f'replay-world-h{h}.npz',source=base,values=val,features=features)
    return replay,latent,result

def run():
    a,b=read_state(500_000),read_state(1_000_000)
    with (RUN/'logs/episodes.jsonl').open('rb') as f:
        episodes=[json.loads(x) for x in f.read(b['log_offsets']['episodes']).splitlines()]
    e=exact(a,b,episodes);del a
    r,latent,w=world(b,episodes)
    log=[]
    with (RUN/'logs/training.jsonl').open('rb') as f:log=[json.loads(x) for x in f.read(b['log_offsets']['training']).splitlines()]
    losses={}
    for start,end in [(0,100_000),(100_000,500_000),(500_000,800_000),(800_000,1_000_000)]:
        group=[x for x in log if start<x['ego_steps']<=end and 'grad_norm' in x]
        losses[end]={k:desc([x[k] for x in group if x[k] is not None]) for k in
            ('consistency_loss','reward_loss','value_loss','grad_norm','pi_grad_norm','pi_entropy')}
        losses[end]['nonfinite_values']=sum(x[k] is None for x in group for k in ('total_loss','grad_norm','pi_grad_norm'))
    output('replay.json',dict(training=e,replay=r,latent=latent,world=w,losses=losses))
    print('Replay complete:',e['reward'],r['eligible_outside_goal'],flush=True)
if __name__=='__main__':run()
