"""Only the private observer runs here. No trainer, simulator updates to disk, or GPU model."""
from base import *
import ctypes as ct, json, time
import cv6_env as cv
from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH
cv.BUILD=OUT/'native'
cfg=json.loads((ROOT/'D1/configs/resolved.json').read_text())['runtime']['algorithm']
fixed=json.loads(VAL_MAP_IDS_PATH.read_text())
lane_size=16
def bridge(plain):
    lib=ROOT/'build/native/ddr_bridge_all.so' if plain else cv.BUILD/'observer.so'
    cv.cv6_bridge.cache_clear()
    cv._compile=lambda:lib
    return cv.cv6_bridge()[0]

def pooling(name,result):
    def hook(module,inputs,y):
        raw=inputs[0]
        mask=raw.ne(0).any(-1) if name=='partner' else (raw[...,:6].ne(0).any(-1)|raw[...,6].ne(1))
        result[name+'_valid']=mask.sum(1).byte().numpy()
        v=y.masked_fill(~mask[...,None],-torch.inf).amax(1)
        b=y.masked_fill(mask[...,None],-torch.inf).amax(1)
        for field,c in [('win',b>v),('tie',b==v)]:
            result[name+'_'+field]=(c & mask.any(1,keepdim=True)).sum(1).byte().numpy()
    return hook

def labels(r,rec,slots,train):
    t,l,i=r['tick'],r.pop('lane'),r.pop('slot')
    a=rec[t,l,i]
    pre=rec[:,:,:,:18];post=rec[:,:,:,18:36]
    assert np.all(a[:,1]==r['track_id']) and np.all(a[:,16]==t)
    assert np.all(a[:,34]==t+1) and np.all(a[:,15]==0)
    ids=a[:,36:67].astype(int)-1
    seen=ids>=0
    n,k=np.nonzero(seen)
    j=ids[n,k]
    b=pre[t[n],l[n],j]
    dx,dy=(b[:,3:5]-a[n,3:5]).T
    expected=np.stack([dx*a[n,5]+dy*a[n,6],dy*a[n,5]-dx*a[n,6],
                       b[:,5]*a[n,5]+b[:,6]*a[n,6],b[:,6]*a[n,5]-b[:,5]*a[n,6],
                       np.copysign(np.hypot(b[:,7],b[:,8]),(b[:,7:9]*b[:,5:7]).sum(1))],1)
    obs=slots[n,k][:,[0,1,4,5,6]]*np.array([50,50,1,1,100])
    assert np.array_equal(seen, (slots!=0).any(2)), (seen.sum(), (slots!=0).any(2).sum())
    assert np.allclose(obs,expected,atol=2e-5),np.abs(obs-expected).max(0)
    missing=pre[...,17].astype(bool)
    mov=(pre[...,0]==3)&(np.hypot(pre[...,10],pre[...,11])>=1)
    r['any_zero']=(missing[t[:,None],l[:,None],ids]&seen).any(1)
    if train:
        # Select exclusively on the observed frame. Identity only enters the target.
        d=np.where(seen,(slots[:,:,:2]**2).sum(2),np.inf)
        q=d.argmin(1); row=np.arange(len(q)); who=ids[row,q]
        p=pre[t,l,who]; ok=(who>=0)&(p[:,9]>0)
        r['partner']=slots[row,q]; r['partner'][who<0]=np.nan
        r['zero']=ok&(p[:,17]>0)
        speed=np.hypot(p[:,10],p[:,11])
        r['move']=np.where(ok&np.isfinite(speed),speed>=1,np.nan).astype('f')
        for h in (1,2,3):
            u=np.minimum(t+h-1,len(post)-1)
            fut=post[u,l,who]; ego=post[u,l,i]
            ok &= (u==t+h-1)&(fut[:,9]>0)&(ego[:,9]>0)&(fut[:,1]==p[:,1])&(fut[:,15]==p[:,15])&(ego[:,15]==0)&(fut[:,16]==t+h)
            if h in (1,3):
                x,y=((fut[:,3:5]-ego[:,3:5])-(p[:,3:5]-a[:,3:5])).T
                r['delta'+str(h)]=np.where(ok[:,None],np.stack([x*a[:,5]+y*a[:,6],y*a[:,5]-x*a[:,6]],1),np.nan)
        return
    r['moving']=mov[t,l].any(1)
    r['visible']=(mov[t[:,None],l[:,None],ids]&seen).any(1)
    assert np.array_equal(r['partner_valid'],seen.sum(1))
    contacts=a[:,67:99].astype(bool)
    p=post[t,l]; affected=p[:,:,17].astype(bool)
    kinds=np.select([p[:,:,0]==1,p[:,:,0]==2,affected,(p[:,:,0]==3)&(p[:,:,9]==1)],[1,2,3,4],0)
    flags=a[:,150:182].astype(int)
    for f,mask in [('ddr',1),('front',4),('ttc',2)]:
        r[f]=((flags&mask!=0)&affected).any(1)
    for code,name in enumerate(('unknown','ctrl','static','zero','other')):
        r['contact_'+name]=((kinds==code)&contacts).any(1)
    r['contact_unknown']|=(r['event']==1)&~contacts.any(1)
    assert (r['event'][contacts.any(1)]==1).all()
    # Retain one copy of each scene entity snapshot and compact per-ego relations.
    r['partners']=ids.astype('i1')
    r['contact']=a[:,67:99].astype('u1')
    r['traffic']=flags.astype('u1')
    r['obs_speed']=slots[:,:,6]*100
    r['arrival']=a[:,148].astype(bool)
    r['arrival_zeroed']=a[:,149].astype(bool)
    for m,prefix in enumerate(('orig_','fix_','clear_')):
        b=a[:,99+16*m:115+16*m]
        for j,name in enumerate('lead_id v_lead v_ref risk p_max progress drive ttc_s'.split()):
            r[prefix+name]=b[:,j].copy()
        r[prefix+'ttc_id']=b[:,13].copy()
        flow=.003*np.clip(b[:,11],0,1)*((b[:,12]>0)&(r['event']==0)&(b[:,5]>0)&(b[:,10]>2.5))
        r[prefix+'total']=b[:,6]+flow+r['goal_term']+b[:,8]+r['comfort_term']+b[:,9]+r['collision_event_term']+r['offroad_event_term']
        if m==0:
            for j,f in enumerate('v_lead v_ref risk p_max progress drive ttc_s'.split(),1):
                assert np.array_equal(r.pop('actual_'+f),b[:,j]),f
            assert np.array_equal(r['orig_total'],r['ddr_reward']),abs(r['orig_total']-r['ddr_reward']).max()
    for f in ('goal','comfort','collision_event','offroad_event'):del r[f+'_term']

@torch.no_grad()
def rollout(ag,maps,train=False,plain=False,check=False):
    path=cfg['drive_map_dir' if train else 'drive_validation_dir']
    env=cv.CV6Env(path,len(maps),EVAL_SEED,2,map_ids=maps,evaluation=True,condition_mode='default',route='Global')
    assert env.cap==32 and env.cfg['dt']==.1
    active=env.active_mask.astype(bool).copy()
    now=active.copy(); first=active.copy()
    names=np.array([v.scenario_ids[0] for v in env.envs],str)
    hooks=[]; pool={}; deep=not (train or plain)
    if deep:
        enc=ag.model._encoder['state'].physical
        for f in ('partner','road'):
            hooks.append(getattr(enc,f+'_encoder').register_forward_hook(pooling(f,pool)))
    if not plain:
        mon=np.zeros((90,len(maps),32,192),'f')
        env.lib.bind_records.argtypes=[ct.c_void_p,ct.c_int]
        env.lib.bind_records.restype=None
    frames=[]
    try:
        for t in range(90):
            lanes=now.any(1)
            if not lanes.any():break
            acted=active&lanes[:,None]; keep=now[acted]
            l,i=np.nonzero(now)
            x=env.actor_observations()[acted]
            assert np.allclose(x[:,-2],1-t/90,atol=1e-6) and np.all(x[:,-5:-2]==1)
            z=ag.model.encode(torch.from_numpy(x),None)
            actions=np.zeros((*active.shape,2),'f')
            actions[acted]=network.actor(ag,z).numpy()
            if not plain:env.lib.bind_records(mon[t].ctypes.data,int(deep))
            o=env.step_all_agents(actions,lanes)
            r=dict(lane=l,slot=i,tick=np.full(len(l),t,dtype=np.int16),track_id=env.track_ids[now],
                   map_id=env.maps[l],scenario_id=names[l],initial=env.init_distances[now],controlled=env.active_counts[l],
                   clean=first[now],speed=np.abs(x[keep,2]*100),z=z.numpy()[keep],action=actions[now],
                   event=o['events'][now],goal=o['reached'][now],limit=o['time_limit'][now],ddr_reward=o['rewards_ddr'][now])
            if check:r['o_t']=x[keep]
            if not plain:r['slots']=x[keep,8:225].reshape(-1,31,7)
            if deep:
                r.update({k:v[keep] for k,v in pool.items()})
                for f in ('goal','comfort','collision_event','offroad_event'):r[f+'_term']=o['reward_terms'][f][now]
                for f,k in zip('v_lead v_ref risk p_max progress drive ttc_s'.split(),
                    'lead_speed_limit_mps reference_speed_mps risk_cost p_max progress drive_reward ttc_capped_s'.split()):
                    r['actual_'+f]=env.components[...,env.ix[k]][now]
            frames.append(r)
            first &= o['events']==0
            now &= ~(o['terminated']|o['truncated'])
        assert not now.any()
    finally:
        for hook in hooks:hook.remove()
        env.close()
    r={k:np.concatenate([a[k] for a in frames]) for k in frames[0]}
    order=np.lexsort((r['tick'],r['slot'],r['lane']))
    r={k:a[order] for k,a in r.items()}
    v,start,_,_,clean=inputs.complete_indices(*(r[f] for f in ['tick','event','goal','limit']),[r['track_id'],r['map_id']])
    assert np.array_equal(clean,r['clean'])
    if not plain:
        labels(r,mon,r.pop('slots'),train)
        if not train:
            r['entities']=mon[:,:,:,:36].transpose(1,0,2,3).copy()
            r['entity_maps']=np.asarray(maps)
    return r

def model(group):
    data=torch.load(ROOT/group/'checkpoints/step-00300000.pt',weights_only=False,map_location='cpu',mmap=True)
    assert data['group']==group and data['gradient_updates']==300000
    return network.build(data)[0]

def smoke():
    ag=model('D1')
    bridge(True); base=rollout(ag,fixed[:16],plain=True,check=True)
    bridge(False); aug=rollout(ag,fixed[:16],check=True)
    counts={k:int((v!=aug[k]).sum()) for k,v in base.items() if k not in ['lane','slot']}
    result=dict(scenes=16,cars=int((base['tick']==0).sum()),frames=len(base['tick']),differences=counts)
    print(result)
    assert not any(counts.values())
    (OUT/'smoke.json').write_text(json.dumps(result,indent=2))

def save(path,r):
    with path.with_suffix('.part').open('wb') as h:np.savez(h,**r)
    Path(h.name).replace(path)

def fixed_set(g):
    path=OUT/f'fixed_{g}.npz'
    if path.exists():return
    ag=model(g)
    chunks=[]
    for b in range(0,256,16):
        chunks.append(rollout(ag,fixed[b:b+16]))
        print(g,b+16)
    r={k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    assert (r['tick']==0).sum()==1802 and (r['initial'][r['tick']==0]>=100).sum()==272
    save(path,r)

def train_set():
    folder=OUT/'train';folder.mkdir(exist_ok=True)
    split=OUT/'split.csv'
    if not split.exists():
        excluded=set()
        for cohort in ('fixed','fresh','independent'):
            excluded.update(inputs.cars('D1',300000,cohort).index.get_level_values(0))
        rows=[]
        for m in np.random.default_rng(1213).permutation(10000):
            with (Path(cfg['drive_map_dir'])/f'map_{m:03d}.bin').open('rb') as h:name=h.read(16).rstrip(b'\0').decode()
            assert name
            if name in excluded: continue
            excluded.add(name);rows.append((name,m))
            if len(rows)==2048:break
        df=pd.DataFrame(rows,columns=['scenario_id','map_id'])
        df['split']=np.repeat(['train','dev','test'],[1638,205,205]);df.to_csv(split,index=False)
    df=pd.read_csv(split,dtype={'scenario_id':str})
    ag=model('D1')
    for n,b in enumerate(range(0,len(df),16)):
        path=folder/f'{n:04d}.npz'
        if path.exists():continue
        sub=df.iloc[b:b+16]
        r=rollout(ag,sub.map_id.tolist(),train=True)
        assert set(r['scenario_id'])==set(sub.scenario_id)
        save(path,r)
        if (n+1)%4==0 or n==0:print('train',n+1,flush=True)

if __name__=='__main__':
    if not (OUT/'smoke.json').exists():smoke()
    bridge(False)
    if 'fixed' in sys.argv:
        for g in ('D1','B1','R1'):fixed_set(g)
    if 'train' in sys.argv:train_set()
