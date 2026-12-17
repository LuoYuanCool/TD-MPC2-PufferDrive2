"""Separate, read-only native reconstruction. No predictions or training are run."""
from setup_m4 import *
from diagnostic_build import prepare
from time import monotonic
from types import SimpleNamespace
import itertools
CACHE=OUT/'environment'
R=OUT/'rollouts'
CFG=SimpleNamespace(**collect.cfg)
EDGE='applicable ego_cell neighbors candidates edge_candidates map_edges native_hits all_hits outside_grid far_mid cap other edge_id segment_id midpoint_cell cell_dx cell_dy segment_length rank midpoint_distance'.split()
MOTION='pre_event unsafe_before unsafe_after reached ddr_goal clean_nominal native_reward obs_incident eligible length acceleration steering beta yaw_delta v0 v_raw v_clipped v_old_heading v_new_heading dot_old dot_new cos_gap ddr_accel zero_cross heading_flip clipped heading0 heading1'.split()
RAW='entity_index track_id ego_type array_size init_valid role slot first_valid first_invalid_after_valid first_return valid_ticks return_segments returned_ticks fast_return_ticks absent_ticks absent_return_ticks wrong_position active_count sdc expert'.split()

def save(d,name):
    p=OUT/name
    d.to_csv(p.with_suffix('.part'),index=False,float_format='%.9g')
    p.with_suffix('.part').replace(p)

def census(lib):
    summary=[]
    for c in (*COHORTS,'training_pool'):
        folder=Path(CFG.drive_map_dir if c=='training_pool' else CFG.drive_validation_dir)
        maps=range(10000) if c=='training_pool' else scene_list('D1',c)
        chunks=[];name=ct.create_string_buffer(17);names=[]
        for m in maps:
            f=os.fsencode(folder/f'map_{m:03d}.bin')
            x=np.zeros((256,20),'i4')
            n=lib.m4_census(f,len(x),x.ctypes.data,name)
            if n>len(x):
                x=np.zeros((n,20),'i4')
                n=lib.m4_census(f,len(x),x.ctypes.data,name)
            assert n>0 and n<=len(x),(f,n)
            chunks.append(np.column_stack((np.full(n,m,'i4'),x[:n])))
            names.append(name.value.decode())
        df=pd.DataFrame(np.concatenate(chunks),columns=['map_id']+RAW)
        df.insert(0,'scenario_id',df.map_id.map(dict(zip(maps,names))))
        df.insert(0,'cohort',c)
        assert not df.duplicated(['scenario_id','entity_index']).any()
        ctrl=df[(df.role==1)&(df.init_valid>0)]
        if c!='training_pool':
            old=pd.read_csv(R/f'{c}_D1/cars.csv',dtype={'scenario_id':str}).set_index(KEY)
            assert len(ctrl)==len(old) and np.array_equal(ctrl.set_index(KEY).loc[old.index].ego_type,old.O0_ego_type)
        save(df,'inventory_'+c+'.csv')
        for role,q in [('raw',df),('not_selected',df[df.role==0]),('controlled',ctrl),
                       ('static',df[df.role==2]),('replay',df[df.role==3])]:
            ret=q[q.first_return>=0]
            summary.append(dict(cohort=c,role=role,scenes=q.scenario_id.nunique(),tracks=len(q),
                vehicles=(q.ego_type==1).sum(),pedestrians=(q.ego_type==2).sum(),cyclists=(q.ego_type==3).sum(),
                initial_invalid_later_valid=(q.first_valid>0).sum(),has_gap=(q.first_invalid_after_valid>=0).sum(),
                returning_tracks=len(ret),returning_scenes=ret.scenario_id.nunique(),segments=q.return_segments.sum(),
                valid_ticks=q.valid_ticks.sum(),returned_ticks=q.returned_ticks.sum(),fast_return_ticks=q.fast_return_ticks.sum(),
                missing_return_ticks=q.absent_return_ticks.sum() if role=='replay' else None,
                permanent=((ret.absent_return_ticks==ret.returned_ticks)&(ret.returned_ticks>0)).sum() if role=='replay' else None,
                wrong_position=q.wrong_position.sum() if role=='replay' else None))
        print('inventory',summary[-1],flush=True)
    save(pd.DataFrame(summary),'inventory.csv')

def probes(lib):
    lib.m4_edge_probe.argtypes=[ct.c_int,ct.c_void_p]
    lib.m4_edge_probe.restype=ct.c_int
    edges=[]
    for i,label in enumerate(['short','long','capacity']):
        x=np.zeros(20,'f')
        code=lib.m4_edge_probe(i,x.ctypes.data)
        edges.append(dict(test=label,event=code,**dict(zip(EDGE,x))))
    print('edge probe',[(r['test'],r['event'],r['all_hits']) for r in edges])
    assert [r['event'] for r in edges]==[2,0,0] and all(r['all_hits']==1 for r in edges)
    save(pd.DataFrame(edges),'edge_probe.csv')
    x=np.array(list(itertools.product(range(-100,101),(.5,1,1.8,2.5,4,6,12),(-1.,0.,1.),np.linspace(-1,1,21),(0.,))),'f')
    y=np.empty((len(x),28),'f')
    lib.m4_motion_scan(len(x),x.ctypes.data,y.ctypes.data)
    z=pd.DataFrame(y,columns=MOTION)
    z['a_long']=x[:,2];z['a_steer']=x[:,3]
    assert z.eligible.eq(1).all() and np.array_equal(z.heading_flip>0,(z.cos_gap<0)&(z.v_clipped!=0))
    save(z.dropna(axis=1,how='all'),'motion_probe.csv')
    print('motion probe',len(z),z.heading_flip.sum())

def replay_batch(ag,maps,actions):
    env=make_env(ag,maps)
    now=env.active_mask.astype(bool).copy()
    trace=[];seen=[]
    try:
        for t in range(90):
            live=now.any(axis=1)
            if not live.any():break
            l,i=np.nonzero(now)
            rec=np.zeros((*now.shape,192),'f')
            env.lib.bind_records(rec.ctypes.data,0)
            o=env.step_all_agents(actions[:,t],live)
            info=rec[l,i]
            assert np.array_equal(info[:,1],env.track_ids[now]) and (info[:,16]==t).all() and (info[:,15]==0).all()
            data=np.column_stack([env.maps[l],env.track_ids[now],info[:,2],i,t+np.zeros(len(i),int),o['events'][now],
                o['reached'][now],o['time_limit'][now],o['kinematics']['speed_mps'][now],o['kinematics']['distance_m'][now],
                o['reward_terms']['goal'][now],info[:,100:160],info[:,21:23],actions[l,t,i]])
            trace.append(data)
            sl,js=np.nonzero(rec[...,162])
            if len(sl):
                assert (rec[sl,js,163]==1).all()
                seen.append(np.column_stack([env.maps[sl],rec[sl,js,1],rec[sl,js,16],rec[sl,js,164:167]]).astype('d'))
            now &= ~(o['terminated']|o['truncated'])
        assert not now.any()
    finally:
        env.close()
    return np.concatenate(trace),seen

def replay_arm(g,c,arm):
    key=c+'_'+g+'_'+arm
    p=R/(c+'_'+g)
    dest=CACHE/key
    dest.mkdir(parents=True,exist_ok=True)
    stamp=dest/'summary.json'
    if '--replay' not in sys.argv and stamp.is_file() and all(f.stat().st_mtime<stamp.stat().st_mtime for f in
            [p/'complete.json',OUT/'diagnostic_build.py',OUT/'census.h',OUT/'absence.h',OUT/'edge.h',OUT/'motion.h']):return
    tic=monotonic()
    with np.load(p/(arm+'.npz')) as f:
        maps=f['maps'].tolist()
        assert maps==scene_list(g,c)
        actions=f['actions']
        ag=SimpleNamespace(cfg=CFG)
        trace=[];seen=[]
        for b in range(0,len(maps),16):
            a,miss=replay_batch(ag,maps[b:b+16],actions[b:b+16])
            trace.append(a);seen.extend(miss)
        data=np.concatenate(trace)
        names='map_id track_id ego_type slot tick event goal limit speed distance goal_reward'.split()+EDGE+MOTION+['missing50','missing15','squared_distance','nearest_missing','near_no_pair','near_still','near_low','near_fast','geometric_overlap','first_overlap_id','pre_x','pre_y','post_x','post_y','a_long','a_steer']
        df=pd.DataFrame(data,columns=names)
        df['batch']=df.map_id.map({m:j//16 for j,m in enumerate(maps)})
        df=df.sort_values(['batch','map_id','slot','tick']).reset_index(drop=True)
        for name in ('map_id','track_id','ego_type','slot','tick','event','goal','limit','speed','distance','goal_reward'):
            assert np.array_equal(df[name],f[name]),(key,name,(df[name]!=f[name]).sum())
        df.insert(0,'scenario_id',f['scenario_id'])
    cars=pd.read_csv(p/'cars.csv',dtype={'scenario_id':str}).sort_values(['map_id','track_id'])
    cars=cars.set_index(KEY)
    for k in ('map_id','track_id','slot','tick','event','ego_type'):df[k]=df[k].astype(int)
    df.insert(0,'arm',arm);df.insert(0,'group',g);df.insert(0,'cohort',c)
    assert (df.native_hits+df[['outside_grid','far_mid','cap','other']].sum(axis=1)==df.all_hits).all()
    assert (df.candidates==np.minimum(df.neighbors,750)).all()
    assert ((df.event==2)==((df.native_hits>0)&(df.event!=1))).all()
    assert ((df.unsafe_after>0)==((df.unsafe_before>0)|(df.event>0))).all()
    assert (df.ddr_goal==df.goal_reward).all() and (df.reached==df.goal).all()
    assert np.allclose(df.ddr_goal,np.where(df.unsafe_after>0,0,df.clean_nominal),atol=1e-6,rtol=0)
    first=df.tick==0;last=first.shift(-1,fill_value=True)
    assert ((df.pre_event[first]>0)==(df.obs_incident[first]>0)).all()
    assert ((df.pre_event[first]>0)==(df.unsafe_before[first]>0)).all()
    assert np.array_equal(df.unsafe_after[~last],df.unsafe_before[~first])
    hit=df.all_hits>0
    miss=hit&(df.native_hits==0)
    net=miss&(df.event==0)
    eligible=df.eligible>0
    flips=df.heading_flip==1
    follow=(~last)&eligible&eligible.shift(-1,fill_value=False)
    err=abs(df.v_new_heading-df.v0.shift(-1))
    assert (err[follow]<1e-5).all(),err[follow].max()
    assert ((df.v_clipped[eligible]*df.v_new_heading[eligible]<0)==flips[eligible]).all()
    d=df.loc[first,KEY+['map_id','ego_type','pre_event','obs_incident']].copy().reset_index(drop=True)
    d.insert(0,'arm',arm);d.insert(0,'group',g);d.insert(0,'cohort',c)
    order=cars.loc[pd.MultiIndex.from_frame(d[KEY])]
    for k in ('safe_success','success','incident','dnf','episode_length','first_incident_tick'):
        d[k]=order[arm+'_'+k].to_numpy()
    d['initial_distance']=order.start_goal_distance.to_numpy()
    for name in ('clean_nominal','ddr_goal','native_reward','unsafe_after'):
        d[name]=df.loc[last,name].to_numpy()
    d['mismatch']=(d.pre_event!=0)&d.safe_success&(d.clean_nominal>0)&(d.ddr_goal==0)
    assert (d.mismatch==(d.safe_success&(d.clean_nominal>0)&(d.ddr_goal==0))).all()
    for k,b in [('edge_miss',miss),('edge_net',net),('eligible',eligible),('flip',flips),('zero_cross',df.zero_cross==1),
                ('missing50',df.missing50>0),('missing15',df.missing15>0),('absent_moving',(df.near_low+df.near_fast)>0),('absent_overlap',df.geometric_overlap>0)]:
        d[k+'_frames']=np.add.reduceat(b.to_numpy(int),np.flatnonzero(first))
    d['safe_with_missed_edge']=d.safe_success&(d.edge_net_frames>0)
    d.to_csv(dest/'cars.csv',index=False)
    examples=df[(df.all_hits>df.native_hits)|flips|(df.missing50>0)].copy()
    examples['edge_miss']=miss[examples.index]
    examples['edge_net']=net[examples.index]
    examples['next_v0']=df.v0.shift(-1).where(follow)[examples.index]
    examples['nearest_absent_distance_m']=np.sqrt(examples.squared_distance.where(examples.missing50>0))
    examples.to_csv(dest/'examples.csv',index=False,float_format='%.9g')
    lost=pd.DataFrame(np.concatenate(seen) if seen else np.empty((0,6)),columns=['map_id','track_id','tick','speed_band','speed_mps','native_vector_error'])
    lost=lost.astype({k:int for k in ('map_id','track_id','tick','speed_band')})
    assert (df[['near_no_pair','near_still','near_low','near_fast']].sum(axis=1)==df.missing50).all()
    assert (lost.speed_band.eq(0)==lost.speed_mps.isna()).all()
    lost.to_csv(dest/'missing.csv',index=False)
    record=dict(cohort=c,group=g,arm=arm,cars=len(d),frames=len(df),
        raw_missing_track_ticks=len(lost),
        absent_no_pair=lost.speed_band.eq(0).sum(),absent_still=lost.speed_band.eq(1).sum(),
        absent_low=lost.speed_band.eq(2).sum(),absent_fast=lost.speed_band.eq(3).sum(),
        near_moving_frames=d.absent_moving_frames.sum(),near_moving_cars=(d.absent_moving_frames>0).sum(),
        near_low_slots=df.near_low.sum(),near_fast_slots=df.near_fast.sum(),
        overlap_frames=d.absent_overlap_frames.sum(),overlap_cars=(d.absent_overlap_frames>0).sum(),missing_tracks=len(lost.drop_duplicates(['map_id','track_id'])),
        missing50_frames=(df.missing50>0).sum(),missing50_cars=(d.missing50_frames>0).sum(),
        missing15_frames=(df.missing15>0).sum(),missing15_cars=(d.missing15_frames>0).sum(),
        pedestrian_frames=(df.ego_type==2).sum(),cyclist_frames=(df.ego_type==3).sum(),
        applicable=df.applicable.sum(),edge_all_frames=hit.sum(),edge_native_frames=(df.native_hits>0).sum(),
        missed_segments=(df.all_hits-df.native_hits).sum(),**{q:df[q].sum() for q in ['outside_grid','far_mid','cap','other']},
        crowded_frames=(df.neighbors>750).sum(),edge_miss=miss.sum(),edge_net=net.sum(),edge_masked=(miss&~net).sum(),
        edge_miss_cars=(d.edge_miss_frames>0).sum(),edge_net_cars=(d.edge_net_frames>0).sum(),
        safe_with_missed_edge=d.safe_with_missed_edge.sum(),initial=(d.pre_event>0).sum(),initial_collision=(d.pre_event==1).sum(),
        initial_offroad=(d.pre_event==2).sum(),initial_safe=((d.pre_event>0)&d.safe_success).sum(),mismatch=d.mismatch.sum(),
        mismatch_nominal=d.clean_nominal[d.mismatch].sum(),motion_frames=eligible.sum(),zero_cross=df.zero_cross.sum(),
        flips=flips.sum(),flip_cars=(d.flip_frames>0).sum(),clip_count=df.clipped.sum(),verified_followups=follow.sum(),
        flip_followups=(follow&flips).sum(),max_v_error=err[follow].max(),max_abs_speed=df.v_clipped.abs().max(),
        motion_sign_disagreement=((df.v_old_heading*df.v_new_heading)<0).sum())
    record={k:v.item() if isinstance(v,np.generic) else v for k,v in record.items()}
    (dest/'summary.json').write_text(json.dumps(record,indent=2))
    print(key,'frames',len(df),'missing',len(lost),'edge',miss.sum(),'goal',d.mismatch.sum(),'flips',flips.sum(),'s',round(monotonic()-tic,2),flush=True)

def main():
    lib=prepare()
    probes(lib)
    replay_arm('D1','fixed','O0')
    if '--replay' in sys.argv or not (OUT/'inventory.csv').is_file() or (OUT/'inventory.csv').stat().st_mtime<(OUT/'census.h').stat().st_mtime:census(lib)
    dirs=[]
    for c in COHORTS:
        for g in groups():
            if not (R/f'{c}_{g}'/'complete.json').is_file(): continue
            for arm in ['O0','O1']:
                replay_arm(g,c,arm)
                dirs.append(CACHE/f'{c}_{g}_{arm}')
    meta=[json.loads((p/'summary.json').read_text()) for p in dirs]
    save(pd.DataFrame(meta),'environment_summary.csv')
    for f,filename in [('cars.csv','environment_cars.csv'),('examples.csv','environment_examples.csv'),('missing.csv','missing_actual.csv')]:
        chunks=[]
        for p,r in zip(dirs,meta):
            d=pd.read_csv(p/f,dtype={'scenario_id':str})
            if f=='missing.csv':
                for k in ('cohort','group','arm'):d[k]=r[k]
            chunks.append(d)
        d=pd.concat([x for x in chunks if len(x)] or chunks[:1],ignore_index=True)
        if f=='missing.csv':
            refs=pd.concat([pd.read_csv(OUT/f'inventory_{c}.csv',dtype={'scenario_id':str}) for c in COHORTS])
            d=d.merge(refs.loc[(refs.role==3),['cohort','scenario_id','map_id','track_id','first_return']],on=['cohort','map_id','track_id'],how='left',validate='many_to_one')
            assert ((d.first_return>=0)&(d.tick>=d.first_return)).all()
        save(d,filename)
    assert not torch.cuda.is_initialized()

if __name__=='__main__':main()

