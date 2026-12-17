"""Paired vehicle and frozen-state estimates with M1 scenario draws."""
from rollout import *
import itertools

DRAWS=m1.DRAWS
assert DRAWS==20000
W=np.random.default_rng(m1.SEED).multinomial(256,np.full(256,1./256),size=DRAWS).astype('d')
PCT=('safe_success','incident','collision','offroad','dnf','success','route_completion',
     'direct','direct_full','direct_low','any_direct','first_collision_direct','first_incident_direct','exposed')
RATES=('events_per_km','collision_per_km','offroad_per_km')
ALL_METRICS=(*PCT,'average_speed',*RATES,'primary_events','contact_events')
def save(df,name):
    p=OUT/name
    df.to_csv(p.with_suffix('.part'),index=False,float_format='%.10g')
    p.with_suffix('.part').replace(p)

def ci(draw):
    result=m1.interval(draw)
    return dict(valid_draws=result['valid_draws'],lo95=result['low_pp'],hi95=result['high_pp'])

def by_scene(si,x):
    return np.bincount(si,weights=np.asarray(x,dtype=float),minlength=256)

def bands(d):
    x=d.start_goal_distance
    yield 'all',np.ones(len(d),bool)
    yield 'O0_exposed',d.O0_exposed
    yield 'O0_unexposed',~d.O0_exposed
    yield 'O0_full_exposed',d.O0_full_frames>0
    yield 'O0_full_unexposed',d.O0_full_frames==0
    yield 'O0_low_only',(d.O0_low_frames>0)&(d.O0_fast_frames==0)
    yield 'O0_low_seen',d.O0_low_frames>0
    yield 'neither_full_exposed',(d.O0_full_frames==0)&(d.O1_full_frames==0)
    yield 'O0_editable',d.O0_edit_frames>0
    yield 'neither_exposed',~d.O0_exposed & ~d.O1_exposed
    yield 'under100',x<100
    yield '100plus',x>=100
    for a,b in [(0,25),(25,50),(50,100),(100,150),(150,200),(200,np.inf)]:
        yield (f'{a}_{b}' if np.isfinite(b) else '200plus'),(x>=a)&(x<b)

def series(d,o):
    f=lambda k:d[o+'_'+k].to_numpy(dtype=float)
    for k in PCT:yield k,f(k),None,100.,'pp'
    yield 'average_speed',f('average_speed'),None,1.,'m/s'
    ce,oe=f('collision_events'),f('offroad_events')
    for k,x in zip(RATES,[ce+oe,ce,oe]):yield k,x,f('distance_m')/1000.,1.,'events/km'
    for k in ('primary_events','contact_events'):yield k,f(k),None,100.,'events/100 cars'

def paired(d):
    si=d.scenario_id.factorize(sort=True)[0]
    assert np.unique(si).size==256
    results=[];delta_draws={}
    for band,mask in bands(d):
        mask=np.asarray(mask)
        n=int(mask.sum())
        if not n: continue
        cnt=by_scene(si,mask)
        stats=dict(cohort=d.cohort.iat[0],group=d.group.iat[0],subset=band,vehicles=n,
            scenarios=int((cnt>0).sum()),rescued=int((mask&d.rescued).sum()),lost=int((mask&d.lost).sum()))
        cols=[cnt]
        pairs=[]
        for (k,x,den,m,u),(_,y,den1,*_) in zip(series(d,'O0'),series(d,'O1')):
            p=0
            if den is not None:
                p=len(cols);cols.extend([by_scene(si,mask*den),by_scene(si,mask*den1)])
            pairs.append((k,p,len(cols),m,u))
            cols.extend([by_scene(si,x*mask),by_scene(si,y*mask)])
        mat=np.stack(cols,axis=1)
        sums=mat.sum(0);samples=W@mat
        for k,p,q,m,u in pairs:
            j=p+1 if p else 0
            aa=m*m1.fraction(sums[q],sums[p])
            bb=m*m1.fraction(sums[q+1],sums[j])
            draws=m*(m1.ratio(samples[:,q+1],samples[:,j])-m1.ratio(samples[:,q],samples[:,p]))
            if band=='all':delta_draws[k]=draws
            results.append(dict(**stats,metric=k,unit=u,O0=aa,O1=bb,delta=bb-aa,**ci(draws),
                    num0=sums[q],den0=sums[p],num1=sums[q+1],den1=sums[j]))
    return results,delta_draws

def checked_cars(g,c):
    d=pd.read_csv(dest(g,c)/'cars.csv',dtype={'scenario_id':str},float_precision='round_trip')
    d=d.rename(columns=lambda x:x.replace('gt1e5','gt_1e_minus_5'))
    assert not d.duplicated(KEY).any() and len(d)==inputs.COUNTS[c]
    assert (d.O1_first_action_diff.ge(0)<=d.O1_first_obs_diff.ge(0)).all()
    changed=d.O1_first_action_diff>=0
    assert (d.loc[changed,'O1_first_action_diff']>=d.loc[changed,'O1_first_obs_diff']).all()
    for o in ('O0','O1'):
        f=lambda k:d[o+'_'+k]
        assert (f('success') & ~f('incident')).equals(f('safe_success'))
        assert (f('incident')==(f('collision')|f('offroad'))).all()
        assert (f('dnf')==(~f('success')&~f('incident'))).all()
        assert not (f('first_edit')==0).any()
        d[o+'_outcome']=np.select([f('safe_success'),f('dnf'),f('first_incident_type')==1],['safe','timeout','collision'],'offroad')
    d['change']=np.select([d.rescued,d.lost,d.O0_outcome!=d.O1_outcome],['rescued','lost','other_change'],'same')
    d['exposure_pair']=np.select([d.exposure_added,d.exposure_removed,d.O0_exposed],['added','removed','both'],'neither')
    # A lane with no input edits to any controlled actor must not diverge.
    affected=d.groupby('scenario_id').O0_edit_slots.transform('sum')>0
    meta=json.loads((dest(g,c)/'complete.json').read_text())
    if meta['O0']['later_life_edits']==0:
        assert not (d.O1_first_obs_diff[~affected]>=0).any()
        assert not (d.O0_outcome[~affected]!=d.O1_outcome[~affected]).any()
    return d.sort_values(KEY).reset_index(drop=True)

def median_tick(x):
    v=x[x>=0]
    return np.median(v) if len(v) else np.nan

def counts(d):
    yes=d.O0_exposed
    rows=[]
    for name,mask in [('all',np.ones(len(d),bool)),('O0_exposed',yes),('O0_unexposed',~yes),
                      ('neither_exposed',d.exposure_pair=='neither'),('added',d.exposure_added),('removed',d.exposure_removed)]:
        f=d[mask]
        r=dict(cohort=d.cohort.iat[0],group=d.group.iat[0],subset=name,cars=len(f),scenes=f.scenario_id.nunique(),
               safe_rescued=f.rescued.sum(),safe_lost=f.lost.sum(),
               rescued_incident=(f.rescued&f.O0_incident).sum(),lost_incident=(f.lost&f.O1_incident).sum(),
               outcome_changes=(f.O0_outcome!=f.O1_outcome).sum(),
               avoided_incident=(f.O0_incident&~f.O1_incident).sum(),new_incident=(~f.O0_incident&f.O1_incident).sum(),
               added=f.exposure_added.sum(),removed=f.exposure_removed.sum(),archive_diff=f.archive_diff.sum(),
               frame_increase=(f.O1_exposure_frames>f.O0_exposure_frames).sum(),
               frame_decrease=(f.O1_exposure_frames<f.O0_exposure_frames).sum())
        for k in ('success','safe_success','collision','offroad','incident','dnf','first_incident_tick','episode_length'):
            r['archive_diff_'+k]=(f['O0_'+k]!=f['archive_'+k]).sum()
        for o in ['O0','O1']:
            r[o+'_initial_moving_frames']=(f[o+'_first_exposure']==0).sum()
            r[o+'_noninitial_no_history_frames']=f[o+'_no_history_frames'].sum()-r[o+'_initial_moving_frames']
            for k in ('episode_length','exposed','exposure_frames','exposure_slots','edit_frames','edit_slots','no_history_slots',
                      'no_history_frames','reverse_slots','direct','any_direct','primary_events','contact_events',
                      'first_incident_direct','first_collision_direct','contact_frames','clean_edits'):
                r[o+'_'+k]=f[o+'_'+k].sum()
        for k in ('O0_first_exposure','O0_first_edit','O1_first_edit','O1_first_obs_diff','O1_first_action_diff',
                  'O1_first_action_diff_gt_1e_minus_5'):
            r[k+'_n']=(f[k]>=0).sum()
            r[k+'_median']=median_tick(f[k])
        rows.append(r)
    return rows

def cross_seed(c,data,draws):
    rows=[]
    for branch in ('B','D'):
        gs=[g for g in data if g.startswith(branch)]
        for k in ALL_METRICS:
            values=[next(r for r in data[g] if r['subset']=='all' and r['metric']==k) for g in gs]
            x=np.array([v['delta'] for v in values])
            avg=np.stack([draws[g][k] for g in gs]).mean(0)
            rows.append(dict(cohort=c,branch=branch,metric=k,unit=values[0]['unit'],models=','.join(gs),
                deltas=','.join('%.9g'%v for v in x),positive=(x>1e-12).sum(),zero=(abs(x)<=1e-12).sum(),
                negative=(x< -1e-12).sum(),mean_delta=x.mean(),**ci(avg)))
    return rows

HEADS=('P','task_value','safe_goal_prob','immediate_incident')
AXES=('long','steer')

def predict(ag,read,z,a):
    p=network.safety_members(ag,z,a,detach=True)[0].mean(0)
    value,safe,_=network.task_scores(ag,z,a)
    now=read(z,a)[1][:,2:].sum(-1,keepdim=True)
    return torch.cat([p,value,safe,now],dim=-1).numpy()

@torch.inference_mode()
def response(g,c,d):
    ag,read=load(g)
    with np.load(dest(g,c)/'states.npz',allow_pickle=False) as f:
        s={k:f[k] for k in f.files}
    y=pd.DataFrame({k:s[k] for k in ['scenario_id','track_id','map_id','tick','clean','event','slots','low_slots','fast_slots']})
    y.insert(0,'group',g);y.insert(0,'cohort',c)
    assert not y.duplicated(KEY+['tick']).any() and len(y)==d.O0_edit_frames.sum()
    assert (y.tick>0).all() and y.clean.sum()==d.O0_clean_edits.sum()
    y['latent_l2']=np.linalg.norm(s['z1']-s['z0'],axis=1)
    for i,axis in enumerate(AXES):
        for k in ('u0','u1','a0','a1'):y[axis+'_'+k]=s[k][:,i]
        y[axis+'_sat']=abs(s['a0'][:,i])>=.99
    for tag,z,a in [('00','z0','a0'),('10','z1','a0'),('11','z1','a1')]:
        blocks=[]
        for j in range(0,len(y),1024):
            sl=slice(j,j+1024)
            blocks.append(predict(ag,read,torch.from_numpy(s[z][sl]),torch.from_numpy(s[a][sl])))
        scores=np.concatenate(blocks)
        assert np.isfinite(scores).all() and (scores>=0).all() and (scores<1.00001).all()
        for i,k in enumerate(HEADS):y[k+'_'+tag]=scores[:,i]
    same=(s['a0']==s['a1']).all(-1)
    for k in HEADS:
        assert np.array_equal(y[k+'_10'][same],y[k+'_11'][same])
    return y.sort_values(KEY+['tick']).reset_index(drop=True)

def response_metrics(y):
    for z in ('a','u'):
        v=np.stack([(y[k+'_'+z+'1']-y[k+'_'+z+'0']).to_numpy() for k in AXES],1)
        name='action' if z=='a' else 'latent_action'
        yield name+'_changed_pct',100.*(v!=0).any(1)
        yield name+'_gt_1e_minus_5_pct',100.*(np.abs(v)>1.e-5).any(1)
    yield 'encoding_changed_pct',100.*(y.latent_l2>0).to_numpy()
    yield 'latent_l2',y.latent_l2.to_numpy()
    for axis in AXES:
        da=(y[axis+'_a1'].astype(float)-y[axis+'_a0']).to_numpy()
        du=(y[axis+'_u1'].astype(float)-y[axis+'_u0']).to_numpy()
        yield axis+'_sat_pct',100.*y[axis+'_sat'].to_numpy()
        yield axis+'_da',da
        yield axis+'_abs_da',abs(da)
        yield axis+'_abs_du',abs(du)
        yield axis+'_u_changed_pct',100.*(du!=0)
        yield axis+'_a_changed_pct',100.*(da!=0)
        yield axis+'_lost_after_tanh_pct',100.*((da==0)&(du!=0))
        yield axis+'_du_gt_1e_minus_3_pct',100.*(abs(du)>1e-3)
        yield axis+'_attenuated_pct',100.*((abs(da)<=1e-5)&(abs(du)>1e-3))
        yield axis+'_gt_1e_minus_5_pct',100.*(abs(da)>1e-5)
        yield axis+'_gt_0p01_pct',100.*(abs(da)>.01)
    for k in HEADS:
        y0,yf,yo=[y[k+'_'+q].to_numpy(float) for q in ('00','10','11')]
        for tag,delta in [('direct',yf-y0),('action',yo-yf),('total',yo-y0)]:
            yield k+'_'+tag,delta
            yield k+'_'+tag+'_abs',abs(delta)

def summarize_response(y,d):
    si=pd.Index(sorted(d.scenario_id.unique())).get_indexer(y.scenario_id)
    assert (si>=0).all()
    rows=[]
    cols=dict(response_metrics(y))
    clean=y.clean.to_numpy()
    subsets={'all_edits':np.ones(len(y),bool),'clean':clean,'post_incident':~clean,
             'low_only':(y.fast_slots==0).to_numpy(),'fast_only':(y.low_slots==0).to_numpy(),
             'both_speeds':((y.low_slots>0)&(y.fast_slots>0)).to_numpy()}
    for k in AXES:
        sat=y[k+'_sat'].to_numpy()
        subsets[k+'_sat']=sat
        subsets[k+'_unsat']=~sat
    for name,mask in subsets.items():
        if not mask.any():continue
        sc=si[mask]
        z=by_scene(sc,np.ones(len(sc)))
        data={k:v[mask] for k,v in cols.items() if name not in ('long_sat','steer_sat','long_unsat','steer_unsat') or k.startswith(name.split('_')[0]+'_')}
        meta=dict(group=y.group.iat[0],cohort=y.cohort.iat[0],subset=name,frames=mask.sum(),
            cars=len(y.loc[mask,KEY].drop_duplicates()),scenes=(z>0).sum())
        mat=np.stack([z]+[by_scene(sc,v) for v in data.values()],1)
        draws=W@mat
        for axis in AXES:
            key=axis+'_attenuated_pct'
            if key in data:
                col=list(data).index(key)+1
                den=list(data).index(axis+'_du_gt_1e_minus_3_pct')+1
                if mat[:,den].sum()>0:
                    rows.append(dict(**meta,metric=axis+'_attenuated_cond_pct',
                        mean=100*mat[:,col].sum()/mat[:,den].sum(),
                        **ci(100*m1.ratio(draws[:,col],draws[:,den])),median=np.nan,p95=np.nan))
        for i,(k,v) in enumerate(data.items(),1):
            vals=m1.ratio(draws[:,i],draws[:,0])
            rows.append(dict(**meta,metric=k,mean=v.mean(),**ci(vals),median=np.median(v),p95=np.quantile(v,.95)))
    return rows

def analyze(gs):
    vehicles=[];pair=[];summary=[];across=[];stat=[];checks=[]
    tmp=OUT/'observation_response.part'
    with tmp.open('w') as h:
        for c in COHORTS:
            raw={};draws={};base=None
            for g in gs:
                print('pair & score',c,g,flush=True)
                d=checked_cars(g,c)
                if base is None:base=d[KEY+['map_id','start_goal_distance']]
                assert base.equals(d[base.columns])
                vehicles.append(d);summary.extend(counts(d))
                raw[g],draws[g]=paired(d)
                pair.extend(raw[g])
                meta=json.loads((dest(g,c)/'complete.json').read_text())
                for o in ('O0','O1'):
                    row=meta[o].copy()
                    row['error_gt_1e_minus_5']=row.pop('error_gt_1e5')
                    checks.append(dict(group=g,cohort=c,arm=o,**row))
                y=response(g,c,d)
                stat.extend(summarize_response(y,d))
                y.to_csv(h,index=False,header=(h.tell()==0),float_format='%.9g')
            across.extend(cross_seed(c,raw,draws))
    tmp.replace(OUT/'observation_response.csv')
    v=pd.concat(vehicles,ignore_index=True)
    assert (len(v)==sum(inputs.COUNTS.values())*len(gs)) and not v.duplicated(['cohort','group']+KEY).any()
    v=v.rename(columns={f'O1_{k}':k for k in ['common_ticks','first_obs_diff','first_action_diff','first_obs_diff_gt_1e_minus_5',
                                'first_action_diff_gt_1e_minus_5','max_obs_diff','max_action_diff']})
    save(v,'vehicle_changes.csv')
    for data,path in [(pair,'paired'),(summary,'changes_summary'),(across,'cross_seed'),(stat,'response_summary'),(checks,'velocity_check')]:
        save(pd.DataFrame(data),path+'.csv')
    assert not torch.cuda.is_initialized()
    print('complete',len(v),'vehicle pairs',len(pair),'paired metrics',len(stat),'response metrics')

