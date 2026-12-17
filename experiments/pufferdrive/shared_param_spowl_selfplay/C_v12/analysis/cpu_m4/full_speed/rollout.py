"""Causal dual closed loop. Only O1's private input array is edited."""
from setup_m4 import *
from collections import Counter
from time import monotonic
CACHE=OUT/'rollouts'
def stack(parts):
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

def correct(x,pre,prev,acted,t,now,counts):
    # The only history is the previous decision snapshot of this exact native lane.
    # Entity columns are M123 monitor.h. Never use the trajectory reference as input.
    l,i=np.nonzero(acted)
    ego=pre[l,i]
    ids=ego[:,36:67].astype(int)-1
    slots=x[:,8:225].reshape(-1,31,7)
    assert np.array_equal(ids>=0,(slots!=0).any(2))
    n,k=np.nonzero(ids>=0)
    j=ids[n,k]
    b=pre[l[n],j,:18]
    a=ego[n]
    dx,dy=(b[:,3:5]-a[:,3:5]).T
    expected=np.stack([dx*a[:,5]+dy*a[:,6],dy*a[:,5]-dx*a[:,6],
            b[:,5]*a[:,5]+b[:,6]*a[:,6],b[:,6]*a[:,5]-b[:,5]*a[:,6],
            np.copysign(np.hypot(b[:,7],b[:,8]),(b[:,7:9]*b[:,5:7]).sum(1))],1)
    actual=slots[n,k][:,[0,1,4,5,6]]*np.array([50,50,1,1,100])
    assert np.allclose(actual,expected,atol=2e-5),np.abs(actual-expected).max(0)
    replay=(pre[...,0]==3)
    good=replay & (pre[...,9]==1) & (pre[...,16]==t) & np.isfinite(pre[...,3:7]).all(-1)
    valid=good & (prev[...,0]==3) & (prev[...,9]==1) & (prev[...,16]==t-1)
    valid &= (pre[...,1]==prev[...,1]) & (pre[...,15]==prev[...,15]) & (pre[...,14]!=2)
    valid &= np.isfinite(prev[...,3:5]).all(-1)
    vx=np.zeros_like(good,dtype='f')
    vy=np.zeros_like(vx)
    vx[valid]=(pre[...,3][valid]-prev[...,3][valid])/np.float32(.1)
    vy[valid]=(pre[...,4][valid]-prev[...,4][valid])/np.float32(.1)
    speed=np.sqrt(vx*vx+vy*vy)
    moving=valid & (speed>0.)
    high=moving & (speed>=1.)
    low=moving & ~high
    signed=np.copysign(speed,vx*pre[...,5]+vy*pre[...,6])
    # The reference is used for exposure and agreement accounting only.
    ref=valid & (pre[...,14]!=4) & np.isfinite(pre[...,10:12]).all(-1)
    err=np.hypot(vx[ref]-pre[...,10][ref],vy[ref]-pre[...,11][ref])
    counts.update(dict(replay_entities=int(replay.sum()),invalid=int((replay&~good).sum()),
        no_prev=int((good&~valid).sum()),init_valid=int(good.sum()) if t==0 else 0,
        init_moving=int((pre[...,17]>0).sum()) if t==0 else 0,
        valid_pairs=int(valid.sum()),ref_pairs=len(err),error_gt_1e5=int((err>1e-5).sum()),
        error_sum=float(err.sum(dtype='d')),moving_pairs=int(moving.sum()),low_pairs=int(low.sum()),fast_pairs=int(high.sum()),
        threshold_mismatch=int((ref & ((np.hypot(pre[...,10],pre[...,11])>=1)!=high)).sum())))
    counts['max_vector_error']=max(counts['max_vector_error'],float(err.max(initial=0)))
    eligible=moving[l[n],j]
    nn,kk=n[eligible],k[eligible]
    values=signed[l[nn],j[eligible]]
    copy=x.copy()
    copy[nn,14+kk*7]=values/np.float32(100)
    diff=copy!=x
    assert diff.sum()==len(nn) and np.all(diff[nn,14+kk*7])
    assert (b[eligible,0]==3).all() and (np.abs(actual[eligible,4])<=.05).all()
    h=b[:,17]>0
    nohist=h & ~valid[l[n],j]
    slow=low[l[n],j]
    tiny=slow & (speed[l[n],j]<.05)
    full=(b[:,0]==3)&(b[:,9]==1)&(np.hypot(b[:,10],b[:,11])>0)
    nofull=full&~valid[l[n],j]
    assert np.all(full[eligible]) and np.array_equal(eligible,full&valid[l[n],j])
    counts.update(all_actor_edits=len(nn),later_life_edits=int((~now[acted][nn]).sum()))
    def per_ego(q):
        return np.bincount(n[q],minlength=len(x)).astype('i2')
    return copy,dict(exposure_slots=per_ego(h),edit_slots=per_ego(eligible),
            low_slots=per_ego(slow),tiny_slots=per_ego(tiny),fast_slots=per_ego(eligible&~slow),full_slots=per_ego(full),full_nohistory_slots=per_ego(nofull),no_history_slots=per_ego(nohist),reverse_slots=per_ego(eligible & (signed[l[n],j]<0)))

def policy(ag,x):
    z=ag.model.encode(torch.from_numpy(x),None)
    u=ag.model._pi(z).chunk(2,-1)[0]
    return z.numpy(),u.numpy(),u.tanh().numpy()

def rollout(ag,maps,offset,ref=None):
    env=make_env(ag,maps)
    active=env.active_mask.astype(bool).copy()
    ids=[env.slot_identity(l,s) for l,s in zip(*np.nonzero(active))]
    now=active.copy()
    prev=np.zeros((*active.shape,18),'f')
    frames=[]; states=[]; hist=[]; counts=Counter()
    recorded=np.zeros((len(maps),90,32,2),'f')
    names=np.array([v.scenario_ids[0] for v in env.envs],str)
    try:
        for t in range(90):
            lanes=now.any(1)
            if not lanes.any():break
            acted=active&lanes[:,None]
            keep=now[acted]
            l,i=np.nonzero(now)
            assert (env.maps[lanes]==np.asarray(maps)[lanes]).all()
            rec=np.zeros((*active.shape,192),'f')
            env.lib.snapshot(env.ptrs,len(maps),lanes.ctypes.data,rec.ctypes.data)
            assert (rec[l,i,1]==env.track_ids[now]).all() and (rec[l,i,15]==0).all()
            assert (rec[l,i,16]==t).all()
            x=env.actor_observations()[acted]
            assert np.allclose(x[:,-2],1-t/90,atol=1e-6) and np.all(x[:,-5:-2]==1)
            y,extra=correct(x,rec,prev,acted,t,now,counts)
            prev=rec[...,:18].copy()
            a=np.zeros((*active.shape,2),'f')
            torch.random.default_generator.manual_seed(EVAL_SEED+offset*1000+t)
            if ref is None:
                z,u,a0=policy(ag,x)
                a[acted]=a0
                hist.append((acted,now.copy(),x,a))
                changed=extra['edit_slots']>0
                take=keep&changed
                if take.any():
                    z1,u1,a1=policy(ag,y)
                    assert np.array_equal(a1[~changed],a0[~changed])
                    states.append(dict(map_id=env.maps[l][changed[keep]],track_id=env.track_ids[now][changed[keep]],
                        tick=np.full(take.sum(),t,'i2'),z0=z[take],z1=z1[take],u0=u[take],u1=u1[take],
                        a0=a0[take],a1=a1[take]))
            else:
                # Preserve O0 BLAS shape and row position for common lanes, including
                # later lives. No action from a closed lane is ever executed.
                if t<len(ref):
                    mask,base_now,bx,ba=ref[t]
                else:
                    mask=base_now=np.zeros_like(acted)
                common=acted&mask
                both=base_now&now
                if common.any():
                    batch=np.zeros_like(bx)
                    batch[common[mask]]=y[common[acted]]
                    a[common]=policy(ag,batch)[2][common[mask]]
                    dx=np.abs(y[both[acted]]-bx[both[mask]]).max(1)
                    da=np.abs(a[both]-ba[both]).max(1)
                    if t==0:
                        assert np.array_equal(active,mask) and np.array_equal(x,bx) and not dx.any() and not da.any()
                more=acted&~mask
                if more.any():
                    a[more]=policy(ag,y[more[acted]])[2]
                for name in ('obs_diff','action_diff'):
                    ar=np.full(len(x),np.nan,'f')
                    if both.any(): ar[both[acted]]=dx if name=='obs_diff' else da
                    extra[name]=ar
            assert np.isfinite(a).all()
            recorded[:,t]=a
            env.lib.bind_records(rec.ctypes.data,1)
            o=env.step_all_agents(a,lanes)
            assert (rec[l,i,34]==t+1).all()
            event=o['events'][now]
            contact=rec[l,i,67:99]
            assert (event[contact.any(1)]==1).all()
            moving=(rec[l,:,18]==3)&(rec[l,:,27]==1)&(np.hypot(rec[l,:,28],rec[l,:,29])>=1)
            full_hit=(rec[l,:,18]==3)&(rec[l,:,27]==1)&(np.hypot(rec[l,:,28],rec[l,:,29])>0)&(contact==2)
            hit=moving&(contact>0)
            primary=moving&(contact==2)
            assert (o['reached'][now]==o['terminated'][now]).all()
            kin=o['kinematics']
            frames.append(dict(map_id=env.maps[l],track_id=env.track_ids[now],scenario_id=names[l],
                slot=i,tick=np.full(len(l),t,'i2'),initial=env.init_distances[now],target=(i==env.targets[l]),
                event=event,goal=o['reached'][now],limit=o['time_limit'][now],
                speed=kin['speed_mps'][now],distance=kin['distance_m'][now],remaining=kin['goal_distance_m'][now],
                contact=hit.any(1),primary=primary.any(1),full_primary=full_hit.any(1),
                ego_type=rec[l,i,2].astype('i1'),goal_reward=o['reward_terms']['goal'][now],
                partner=np.where(primary.any(1),rec[l,primary.argmax(1),19],-1).astype('i4'),
                **{k:v[keep] for k,v in extra.items()}))
            now &= ~(o['terminated']|o['truncated'])
        assert not now.any()
    finally:
        env.close()
    data=stack(frames)
    order=np.lexsort((data['tick'],data['slot'],data['map_id']))
    return {k:v[order] for k,v in data.items()},states,hist,ids,counts,recorded

def summarize(x):
    t=x['tick']; e=x['event']
    v,start,first,kind,clean=inputs.complete_indices(t,e,x['goal'],x['limit'],[x['track_id'],x['map_id'],x['scenario_id']])
    end=np.r_[start[1:],len(t)]-1
    n=end-start+1
    def total(q):return np.add.reduceat(q,start,dtype=np.float64 if q.dtype.kind=='f' else np.int64)
    def onset(q):
        k=np.minimum.reduceat(np.where(q,t,999),start)
        return np.where(k==999,-1,k)
    success=x['goal'][end]
    change=(e!=np.roll(e,1))|(t==0)
    hit=e==1
    hit_tick=onset(hit)
    primary=x['primary']
    i0=x['initial'][start]
    info=dict(scenario_id=x['scenario_id'][start],track_id=x['track_id'][start],
              map_id=x['map_id'][start],start_goal_distance=i0,is_target=x['target'][start])
    out=dict(episode_length=n,success=success,safe_success=success&(kind==0),dnf=~success&(kind==0),
        collision=total(hit)>0,offroad=total(e==2)>0,incident=kind>0,first_incident_tick=np.where(kind>0,first,-1),
        first_incident_type=kind,collision_events=total(hit&change),offroad_events=total((e==2)&change),
        distance_m=total(x['distance']),average_speed=total(x['speed'])/n,
        route_completion=np.where(success,1.,np.clip(1-x['remaining'][end].astype('d')/np.maximum(i0.astype('d'),1e-6),0,1)),
        contact_frames=total(x['contact']),primary_frames=total(primary),
        contact_events=total(hit&change&x['contact']),primary_events=total(hit&change&primary),
        direct=total(primary)>0,any_direct=total(x['contact'])>0,
        first_collision_direct=total((t==hit_tick[v])&x['contact'])>0,
        first_incident_direct=total((t==first[v])&x['contact'])>0,
        first_direct=onset(primary),first_partner=np.where(total(primary)>0,x['partner'][start+np.maximum(onset(primary),0)],-1))
    out['ego_type']=x['ego_type'][start]
    out['direct_full']=total(x['full_primary'])>0
    out['direct_low']=total(x['full_primary'] & ~primary)>0
    out['low_only_frames']=total((x['low_slots']>0)&(x['fast_slots']==0))
    out['low_and_fast_frames']=total((x['low_slots']>0)&(x['fast_slots']>0))
    for k in ('exposure','edit','no_history','reverse','low','tiny','fast','full','full_nohistory'):
        q=x[k+'_slots']
        out[k+'_slots']=total(q)
        out[k+'_frames']=total(q>0)
        out['first_'+k]=onset(q>0)
    out['clean_edits']=total((x['edit_slots']>0)&clean)
    out['exposed']=out['exposure_frames']>0
    if 'obs_diff' in x:
        out['common_ticks']=total(np.isfinite(x['obs_diff']))
        for k in ('obs_diff','action_diff'):
            out['first_'+k]=onset(x[k]>0)
            out['first_'+k+'_gt1e5']=onset(x[k]>1e-5)
            out['max_'+k]=np.fmax.reduceat(x[k],start)
    return pd.DataFrame(info).set_index(KEY,verify_integrity=True),pd.DataFrame(out),clean

def combine(parts):
    m=max(p['max_vector_error'] for p in parts)
    r=Counter()
    for p in parts:r.update(p)
    r['max_vector_error']=m
    return dict(r)

def dest(g,c):return CACHE/f'{c}_{g}'
@torch.inference_mode()
def evaluate(g,c):
    start=monotonic()
    path=dest(g,c)
    path.mkdir(parents=True,exist_ok=True)
    ag,read=load(g); maps=scene_list(g,c)
    data0=[];data1=[];states=[];checks=[[],[]];act0=[];act1=[]
    print('start',c,g,flush=True)
    for b in range(0,256,16):
        m=maps[b:b+16]
        o0,s,ref,ident,stat,actions=rollout(ag,m,b)
        act0.append(actions)
        checks[0].append(stat);data0.append(o0);states.extend(s)
        o1,_,_,ident1,stat,actions=rollout(ag,m,b,ref)
        act1.append(actions)
        assert ident==ident1
        checks[1].append(stat);data1.append(o1)
        del ref
        if b%64==48:print(c,g,b+16,round(monotonic()-start,1))
    x0,x1=stack(data0),stack(data1)
    for name,x,actions in [('O0',x0,act0),('O1',x1,act1)]:
        collect.save(path/(name+'.npz'),dict(maps=maps,actions=np.concatenate(actions),**x))
    base,y0,clean=summarize(x0)
    other,y1,_=summarize(x1)
    assert base.equals(other) and len(base)==inputs.COUNTS[c] and base.is_target.sum()==256
    assert np.array_equal(y1.common_ticks,np.minimum(y0.episode_length,y1.episode_length))
    keys=base.index
    archive=inputs.cars(g,300000,c).loc[keys]
    assert (base.map_id==archive.map_id).all() and np.allclose(base.start_goal_distance,archive.start_goal_distance,atol=1e-5)
    assert (base.is_target==archive.is_target).all()
    meta=['success','safe_success','dnf','collision','offroad','incident','first_incident_tick','episode_length']
    df=pd.concat([base.reset_index(),y0.add_prefix('O0_'),y1.add_prefix('O1_'),
                  archive[meta].reset_index(drop=True).add_prefix('archive_')],axis=1)
    df.insert(0,'group',g);df.insert(0,'cohort',c)
    df['rescued']=~y0.safe_success&y1.safe_success
    df['lost']=y0.safe_success&~y1.safe_success
    df['exposure_added']=~y0.exposed&y1.exposed
    df['exposure_removed']=y0.exposed&~y1.exposed
    df['archive_diff']=(y0.safe_success!=df.archive_safe_success)|(y0.incident!=df.archive_incident)
    if c=='fixed':
        assert (base.start_goal_distance>=100).sum()==272
    if c=='fixed' and g in ('B1','D1'):
        with np.load(ORIG/f'fixed_{g}.npz') as m:
            old=pd.MultiIndex.from_arrays([m[k] for k in ('map_id','track_id','tick')])
            idx=old.get_indexer(pd.MultiIndex.from_arrays([x0[k] for k in ('map_id','track_id','tick')]))
            print('M1 overlap',int((idx>=0).sum()),len(idx),len(old))
            assert np.all(idx>=0) and len(idx)==len(old)
            assert np.array_equal(m['any_zero'][idx],x0['exposure_slots']>0)
            assert np.array_equal(m['event'][idx],x0['event'])
    if c=='fixed' and g=='D1':
        assert (y0.exposed.sum(),y0.exposure_frames.sum())==(479,12152)
    s=stack(states)
    idx=pd.MultiIndex.from_arrays([x0[k] for k in ('map_id','track_id','tick')]).get_indexer(
        pd.MultiIndex.from_arrays([s[k] for k in ('map_id','track_id','tick')]))
    assert len(idx)==(x0['edit_slots']>0).sum() and (idx>=0).all() and (x0['edit_slots'][idx]>0).all()
    s.update(clean=clean[idx],event=x0['event'][idx],scenario_id=x0['scenario_id'][idx],slots=x0['edit_slots'][idx],low_slots=x0['low_slots'][idx],fast_slots=x0['fast_slots'][idx])
    collect.save(path/'states.npz',s)
    df.to_csv(path/'cars.csv',index=False)
    record=dict(group=g,cohort=c,seconds=round(monotonic()-start,2),O0=combine(checks[0]),O1=combine(checks[1]))
    print(c,g,'safe',y0.safe_success.sum(),y1.safe_success.sum(),'incident',y0.incident.sum(),y1.incident.sum(),
          'rescued/lost',df.rescued.sum(),df.lost.sum(),'archive diff',df.archive_diff.sum(),
          'exposure',y0.exposed.sum(),y0.exposure_frames.sum(),'edits',len(idx),record['seconds'])
    assert not torch.cuda.is_initialized()
    (path/'complete.json').write_text(json.dumps(record,indent=2))

