"""Joint process + clean reach return and fixed native first-action forks."""
from m6 import (ROOT,OUT,STORE,BASE,V9,SPEC,MODES,RD,RG,SEED,BATCH,load,fit,amp,rmse,clock,
                np,torch,F,deepcopy,json,restore,rng_copy,policy_actions,Forks,candidates,math,
                VAL_MAP_IDS_PATH,task_scores,atomic_write_json,atomic_torch_save,read,_rollout)
from interventions import SPEC as PREVIOUS
from unittest.mock import patch

for key in ('radius','min_gradient_norm','random_repeats','batch'):
    assert PREVIOUS[key]==SPEC['first_action'][key]
ARMS=('base','rand0','rand1')+tuple(name+d for name in MODES for d in ('+','-'))


def mu(pi,z):
    return torch.tanh(pi(z)[...,:2])


def drive(ag,z,a):
    logits=ag.model.Q(z,a,None,return_type='all')
    return math.two_hot_inv(logits,ag.cfg).mean(0)


def value(ag,net,pi,z,a,m,mode):
    """Task terminates at first incident or reach. Drive continues on incident until actual end."""
    h=MODES[mode]
    use_drive=mode!='H3-Task'
    use_task=mode!='H3-Drive'
    if not h:
        return drive(ag,z,a)+m*task_scores(ag,z,a)[0]
    joint=0.
    if not use_drive:
        joint=joint+drive(ag,z,a)
    if not use_task:
        joint=joint+m*task_scores(ag,z,a)[0]
    more=(z[:,-1:]>0.5/90)
    wd=more.float()
    wt=wd*m
    for _ in range(h):
        inp=torch.cat((z,a),dim=-1)
        clean,reached,hit,hit_reached=net[1](inp).softmax(-1).split(1,-1)
        if use_drive:
            joint=joint+wd*(net[0](inp)*net.sd+net.mu)
        if use_task:
            joint=joint+wt*reached
        z=ag.model.next(z,a,None)
        if mode=='H3-stop':
            # Leaf retains identical floating point kernels, with no path to the previous action.
            z=z.detach().requires_grad_(torch.is_grad_enabled())
        # Weights of expired rows are exactly zero; no action or score past their deadline contributes.
        more=(z[:,-1:]>0.5/90)
        wd=wd*RD*(clean+hit)*more
        wt=wt*RG*clean*more
        a=mu(pi,z)
    if use_drive:
        joint=joint+wd*drive(ag,z,a)
    if use_task:
        joint=joint+wt*task_scores(ag,z,a)[0]
    return joint


def sync():
    torch.cuda.synchronize()
    return clock()


def get_grad(ag,net,pi,z,a,m,mode,params=None):
    t=sync()
    if params is not None:
        a=mu(pi,z)
    else:
        a=a.detach().requires_grad_(True)
    pred=value(ag,net,pi,z,a,m,mode)
    obj=pred.mean() if params is not None else pred.sum()
    t1=sync()
    if params is None:
        gradient,=torch.autograd.grad(obj,a)
    else:
        gradient=torch.cat([g.flatten() for g in torch.autograd.grad(obj,params)])
    t2=sync()
    if not torch.isfinite(gradient).all() or not torch.isfinite(pred).all():
        raise FloatingPointError(mode)
    return pred.detach(),gradient.detach(),dict(forward=t1-t,grad=t2-t1,n=len(z))


@torch.no_grad()
def native(br,ag,controls,a,valid,m):
    """C_v9 fork protocol; record true two discounts from this pre-action snapshot."""
    env,ii=br.env,br.targets
    restore(env,br.batch)
    rng_copy(br.libc)
    torch.manual_seed(br.seed)
    actions=controls.copy()
    actions[ii]=a
    live=valid.copy()
    col,off,reach=np.zeros((3,len(a)),bool)
    steps,speed,proc,remain,total,goals,task=np.zeros((7,len(a)))
    for k in range(env.max_steps):
        if not live.any():
            break
        if k:
            actions[br.active]=policy_actions(ag,env.actor_observations()[br.active],deterministic=True)
        o=env.step_all_agents(actions,live)
        col|=live&(o['events'][ii]==1)
        off|=live&(o['events'][ii]==2)
        reach|=live&o['reached'][ii]
        end=o['terminated'][ii]|o['truncated'][ii]
        assert np.array_equal(live&end,live&(o['reached'][ii]|o['time_limit'][ii]))
        speed[live]+=o['kinematics']['speed_mps'][ii][live]
        remain[live]=o['kinematics']['goal_distance_m'][ii][live]
        reward,goal=[v[ii][live].astype(float) for v in (o['rewards_ddr'],o['reward_terms']['goal'])]
        total[live]+=RD**k*reward
        proc[live]+=RD**k*(reward-goal)
        goals[live]+=goal
        task[live]+=RG**k*goal
        steps+=live
        live &= ~end
    assert not live.any()
    safe=reach&~(col|off)
    if not np.allclose(goals,m*safe,atol=2e-5):
        raise RuntimeError('Goal payout or clean-state mask mismatch')
    assert np.allclose(task,m*safe*RG**(steps-1),atol=2e-5)
    distance=np.asarray([r['start_goal_distance'] for r in br.rows])
    return dict(joint=proc+task,process=proc,task=task,ddr95=total,safe=safe,
                collision=col,offroad=off,incident=col|off,timeout=~reach,nohit_timeout=~(reach|col|off),
                speed=speed/np.maximum(1,steps),steps=steps,completion=np.where(reach,1.,np.clip(1-remain/np.maximum(distance,1e-6),0.,1.)))


def fork_batch(ag,net,br,radius):
    tr=clock()
    z=ag.model.encode(torch.as_tensor(br.obs,device=ag.device),None).detach()
    assert np.array_equal((z[:,-1]*90).round().cpu().numpy(),[90-row['tick'] for row in br.rows])
    controls=np.stack([v[3] for _,v in br.batch])
    anchor=controls[br.targets]
    a=torch.as_tensor(anchor,device=ag.device)
    m0=amp([r['start_goal_distance'] for r in br.rows],radius)
    m=torch.as_tensor(m0,dtype=torch.float32,device=ag.device)[:,None]
    gradients,values,times={},{},{}
    for mode in MODES:
        val,grad,t=get_grad(ag,net,ag.model._pi,z,a,m,mode)
        gradients[mode]=grad.cpu().numpy()
        values[mode]=val.cpu().numpy()
        times[mode]=t
    np.testing.assert_array_equal(values['H3'],values['H3-stop'])
    # Inherit the V9 matched radius and orientation lottery, now maximize the return.
    acts=candidates(br.rows,anchor,{k:-v for k,v in gradients.items()})
    acts={k.replace('_decrease','+').replace('_reverse','-'):v for k,v in acts.items()}
    assert tuple(acts)==ARMS
    all_a=np.stack(list(acts.values()),1)
    valid=np.ones(all_a.shape[:2],bool)
    labels=[]
    for i,action in enumerate(acts.values()):
        same=(all_a[:,:i]==action[:,None]).all(-1)
        valid[:,i]=~same.any(1)
        outcome=native(br,ag,controls,action,valid[:,i],m0)
        for j in range(i):
            for key in outcome:
                outcome[key][same[:,j]]=labels[j][key][same[:,j]]
        labels.append(outcome)
    labels={k:np.stack([d[k] for d in labels],1) for k in labels[0]}
    with torch.no_grad():
        xx=z.repeat_interleave(len(acts),dim=0)
        mm=m.repeat_interleave(len(acts),dim=0)
        aa=torch.as_tensor(all_a,device=z.device).flatten(0,1)
        pred={}
        for method in MODES:
            pred[method]=value(ag,net,ag.model._pi,xx,aa,mm,method).view(len(z),-1).cpu().numpy()
            assert np.isfinite(pred[method]).all()
        assert np.array_equal(pred['H3-stop'],pred['H3'])
    return dict(arms=ARMS,ids=[row['snapshot'] for row in br.rows],actions=all_a,keep=valid,labels=labels,
                gradients=gradients,pred=pred,values=values,times=times,elapsed=clock()-tr)


def branches(ag,net,radius):
    records=read(V9/'snapshots.pt')
    with np.load(ROOT.parent/'C_v9/artifacts/R/evaluations/300000/first_life.npz') as d:
        keys={(str(s),int(i),int(t)) for s,i,t in zip(*(d[k][d['clean_before']] for k in ['scenario_id','track_id','tick']))}
        assert all((r['scenario_id'],r['track_id'],r['tick']) in keys for r,_,_ in records)
    start=clock()
    for k in range(0,len(records),BATCH):
        path=STORE/f'forks_{k:04}.pt'
        if path.exists():
            continue
        br=Forks(ag.cfg,records[k:k+BATCH])
        try:
            result=fork_batch(ag,net,br,radius)
        finally:
            br.env.close()
        atomic_torch_save(result,path)
        print('M6 snapshot forks',k+len(br.rows),len(records),round(clock()-start,2),'s',flush=True)


def actor_directions(ag,net,frames):
    pi=deepcopy(ag.model._pi).eval().requires_grad_(True)
    params=tuple(pi.parameters())
    z=frames['z'].to(ag.device)
    m=(frames['amplitude']*frames['clean']).to(ag.device)
    values,gradients,times={},{},{}
    for mode in MODES:
        values[mode],gradients[mode],times[mode]=get_grad(ag,net,pi,z,None,m,mode,params)
    assert torch.equal(values['H3'],values['H3-stop'])
    gen=torch.Generator(device=ag.device).manual_seed(SEED+3)
    for i in range(SPEC['actor']['random_repeats']):
        gradients[f'Random{i}']=torch.randn(gradients['H3'].shape,device=ag.device,generator=gen)
    return gradients,times


@torch.no_grad()
def equal_step(ag,z,gradient):
    pi=deepcopy(ag.model._pi).eval()
    base=mu(pi,z)
    target=SPEC['actor']['rms']
    norm=gradient.norm()
    assert norm>0 and torch.isfinite(norm)
    direction=gradient/norm
    p=list(pi.parameters())
    refs=list(ag.model._pi.parameters())
    def rms(length):
        j=0
        for v,w in zip(p,refs):
            s=v.numel()
            v.copy_(w+length*direction[j:j+s].view_as(v))
            j+=s
        assert j==len(gradient)
        return rmse(base,mu(pi,z))
    hi=1e-4
    while rms(hi)<target:
        hi*=2
        if hi>1e5:
            raise ValueError('No solution for RMS')
    lo=0.
    for _ in range(26):
        mid=(lo+hi)/2
        if rms(mid)<target:
            lo=mid
        else:
            hi=mid
    observed=rms(hi)
    assert abs(observed-target)<1.e-6
    return pi,observed,hi


def actors(ag,net,frames):
    grad,times=actor_directions(ag,net,frames)
    summary={'forward_equal':True,'time':times,'methods':{}}
    reference=ag.model._pi
    maps=json.loads(VAL_MAP_IDS_PATH.read_text())
    z=frames['z'].to(ag.device)
    for key,direction in grad.items():
        start=clock()
        path=STORE/f'actor_{key}.pt'
        if path.exists():
            summary['methods'][key]=read(path)['info']
            continue
        actor,change,delta=equal_step(ag,z,direction)
        with patch.object(ag.model,'_pi',actor):
            assert ag.model._pi is actor
            _,rows,_=_rollout(ag,ag.cfg,maps,None,False)
        assert ag.model._pi is reference and len(rows)==1802
        entry=dict(step_l2=delta,rms=change,norm=float(direction.norm()),seconds=clock()-start,
                   cos={k:float(F.cosine_similarity(direction,g,dim=0)) for k,g in grad.items()})
        print('M6 Actor',key,entry['rms'],'safe',sum(r['safe_success'] for r in rows),flush=True)
        summary['methods'][key]=entry
        atomic_torch_save(dict(rows=rows,info=entry),path)
    atomic_write_json(OUT/'actors.json',summary)
    assert not any(p.requires_grad for p in ag.model.parameters())


def timing():
    """Exclude one-time startup. Reuse exactly the probe samples and temporary actors."""
    ag=load()
    net,frames,_=fit(ag)
    measured=json.loads((OUT/'actors.json').read_text())
    values=[]
    for i in range(6):
        gradients,times=actor_directions(ag,net,frames)
        for mode,grad in gradients.items():
            old=measured['methods'][mode]
            assert np.isclose(old['norm'],float(grad.norm()),rtol=1.e-5)
            if i==1:
                _,rms,length=equal_step(ag,frames['z'].to(ag.device),grad)
                assert np.isclose(old['step_l2'],length,rtol=1.e-5)
        if i:
            values.append(times)
    atomic_write_json(OUT/'actors_timing.json',dict(samples=values,
        median_ms={m:{key:1000*float(np.median([v[m][key] for v in values])) for key in ('forward','grad')} for m in MODES}))


if __name__=='__main__':
    ag=load()
    net,frames,radius=fit(ag)
    actors(ag,net,frames)
    if not (OUT/"actors_timing.json").exists():
        timing()
    branches(ag,net,radius)
    print('All M6 native interventions finished. CUDA peak GiB',torch.cuda.max_memory_allocated()/2**30)

