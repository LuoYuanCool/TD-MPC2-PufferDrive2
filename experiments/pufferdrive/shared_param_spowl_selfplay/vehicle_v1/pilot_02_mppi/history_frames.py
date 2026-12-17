"""Pilot_01 equal-identity event order, near-boundary context and supplementary nodes."""
from pathlib import Path
import json, itertools
import numpy as np
import pandas as pd
from history_nodes import ROOT, OLD, OUT, SETS, GROUPS, KEY, TRUTH, fleet, summarize

SPECIAL=pd.read_csv(ROOT.parent/'manifests/velocity_xy_exceptions.csv',dtype={'scenario_id':str})
GRP=['cohort','scenario_id','track_id']
COL='first_collision'
OFF='first_offroad'


def folder(g,c,n=300000):
    return ROOT/'eval'/g/str(n)/c/'A_all'


def validate(g,c,n):
    base=folder(g,c,n)
    x=json.loads((base/'summary.json').read_text())
    i=x['identity']
    assert (i['group'],i['step'],i['cohort'],i['mode'],i['scope'],i['seed'],i['eval_seed'])==(g,n,c,'A','all',1,20261119)
    spec=json.loads((OLD/g/'configs/resolved.json').read_text())
    old=json.loads((OLD/g/'evaluations'/str(n)/'default_actor.json').read_text())
    assert x['precision']==old['precision'] and i['gpu']==spec['startup_gpu']['name']
    assert i['checkpoint']==old['checkpoint']
    veh=fleet(base/'vehicles.csv',c)
    if n==300000:
        assert x['old_reproduction']['vehicles']==len(veh)
    return veh


def get_views(g,c):
    v=validate(g,c,300000)
    with np.load(folder(g,c)/'frames.npz') as data:
        x=dict(data)
    first=np.flatnonzero(x['tick']==0)
    stop=np.r_[first[1:],len(x['tick'])]
    views={}
    order=[]
    for a,b in zip(first,stop):
        key=(x['scenario_id'][a],x['track_id'][a])
        assert key not in views and all((x[k][a:b]==x[k][a]).all() for k in KEY)
        z={k:y[a:b] for k,y in x.items()}
        views[key]=z
        assert np.array_equal(z['tick'],np.arange(b-a))
        ev=z['event']
        assert np.isin(ev,[0,1,2]).all()
        i=np.flatnonzero(ev)
        t=i[0] if len(i) else -1
        co=np.flatnonzero(ev==1)
        of=np.flatnonzero(ev==2)
        c0=co[0] if len(co) else -1
        o0=of[0] if len(of) else -1
        dual=np.flatnonzero(z['dual_hit'])
        order.append(dict(scenario_id=key[0],track_id=key[1],n=b-a,first_native=int(ev[t]) if len(i) else 0,t=t,
                          first_collision_tick=c0,first_offroad_tick=o0,first_dual_tick=int(dual[0]) if len(dual) else -1,
                          first_geom_dual=bool(len(i) and z['dual_hit'][t]),any_geom_dual=bool(len(dual)),
                          reentry_frames=int((z['returned']>0).sum()),return_overlap=bool(z['return_collision'].any())))
    order=pd.DataFrame(order).set_index(KEY).sort_index()
    assert order.index.equals(v.index)
    for k,w in [('first_native','first_event'),('t','first_incident_tick'),('n','episode_length')]:
        np.testing.assert_array_equal(order[k],v[w])
    assert np.array_equal(order.first_collision_tick>=0,v.collision)
    assert np.array_equal(order.first_offroad_tick>=0,v.offroad)
    v=v.join(order)
    v[COL]=v.first_native==1
    v[OFF]=v.first_native==2
    v['same_native']=(v.first_collision_tick==v.first_offroad_tick)&v.incident
    v['unknown']=v.incident&~(v[COL]|v[OFF])
    assert not (v.same_native|v.unknown).any()
    v['cohort']=c
    v['group']=g
    return v,views


def local(z,t):
    """Same absolute tick t in each rollout. Avoid padding trajectories that ended early."""
    x=dict(comparable=(t<len(z['tick'])))
    if not x['comparable']:
        return x
    z={k:u[:t+1] for k,u in z.items()}
    pre=z['speed_pre']
    assert np.isfinite(pre).all()
    # Curvature is prospective and may be zero when a lane is unidentified.
    x.update(v_start=pre[0],v_t=pre[t],steering_t=z['steering'][t],heading_change_t=z['heading_change'][t],
             margin_start=z['edge_margin'][0],margin_t=z['edge_margin'][t],curvature_t=z['curvature'][t],neighbors_t=z['neighbors'][t],
             old_event_any=(z['event'][:t]!=0).any(),n_available=t+1)
    for h in (3,5,10):
        for source,tag in [('speed_pre','speed'),('steering','steer'),('edge_margin','margin'),
                           ('curvature','curvature'),('neighbors','neighbors'),('heading_change','yaw')]:
            x[f'{tag}_minus{h}']=z[source][t-h] if t>=h else np.nan
    sl=slice(max(0,t-10),t+1)
    x['reentry_near']=bool(z['returned'][sl].any())
    x['return_overlap_near']=bool(z['return_collision'][sl].any())
    x['reentry_t']=bool(z['returned'][t])
    x['speed_outlier']=bool((pre[sl]>40).any())
    x['critical_start']=bool(z['edge_margin'][0]<=.5)
    x['curvature_max']=float(max(z['curvature'][sl]))
    x['steer_peak']=float(np.abs(z['steering'][sl]).max())
    # Earliest strong correction and steering maximum in the final 1 second, in 0.1 s units.
    x['peak_lead']=int(min(10,t)-np.abs(z['steering'][sl]).argmax())
    sr=np.flatnonzero(np.abs(z['steering'][sl])>=.1)
    x['steer_lead']=min(10,t)-sr[0] if len(sr) else np.nan
    x['has_steer']=bool(len(sr))
    x['turn']=x['curvature_max']>=.01
    x['speed_entry']=pre[t-5] if t>=5 else np.nan
    # Earliest >=.01 m^-1 look-ahead in this 1s window and response delay.
    ix=np.flatnonzero(z['curvature'][sl]>=.01)
    if len(ix):
        j=max(0,t-10)+ix[0]
        x.update(turn_tick=j,turn_v=pre[j],turn_already_visible=bool(ix[0]==0))
        x['turn_steer_delay_s']=np.nan if not len(sr) else .1*(sr[0]-ix[0])
    else:
        x.update(turn_tick=np.nan,turn_v=np.nan,turn_already_visible=False,turn_steer_delay_s=np.nan)
    return x


def adjacent(data):
    """300K original actors and supplementary B/D nodes only."""
    rows=[]
    for g,c,n in itertools.product(('B','D'),SETS,(280000,290000,300000)):
        if n==300000:
            t=data[g].loc[c]
        elif c=='fixed':
            t=fleet(OLD/g/'evaluations'/str(n)/'default_actor_all_vehicles.csv',c)
        elif (folder(g,c,n)/'summary.json').exists():
            t=validate(g,c,n)
        else:
            continue
        rows.append(dict(group=g,cohort=c,step=n,**summarize(t)))
    pd.DataFrame(rows).to_csv(OUT/'adjacent.csv',index=False)


def frame_stats():
    data={}
    views={}
    for g in GROUPS:
        parts={}
        for c in SETS:
            v,z=get_views(g,c)
            parts[c]=v
            views[g,c]=z
        data[g]=pd.concat(parts,names=['cohort']).drop(columns='cohort')
    for x in data.values():
        assert x.index.equals(data['B'].index) and len(x)==4511
    adjacent(data)
    cols=['group','map_id','is_target','start_goal_distance','starts_inside_goal_radius','long','reset_event','episode_length',
          'first_incident_tick','first_native','first_collision_tick','first_offroad_tick',COL,OFF,'same_native','unknown',
          'first_geom_dual','any_geom_dual','first_dual_tick','collision','offroad','reentry_frames','return_overlap']+TRUTH
    pd.concat([x[cols] for x in data.values()]).to_csv(ROOT/'first_events.csv')
    rows=[]
    overlap=[]
    changes=[]
    switches=[]
    special=set(zip(SPECIAL.cohort,SPECIAL.scenario_id))
    for cohort in (*SETS,'pooled'):
        t={g:(d.loc[[cohort]] if cohort!='pooled' else d) for g,d in data.items()}
        for g,d in t.items():
            stats={j:int(d[j].sum()) for j in [COL,OFF,'same_native','unknown','first_geom_dual','any_geom_dual','offroad','collision','incident','return_overlap']}
            rows.append(dict(group=g,cohort=cohort,n=len(d),both=int((d.collision&d.offroad).sum()),
                             offroad_only=int((d.offroad&~d.collision).sum()),collision_only=int((~d.offroad&d.collision).sum()),
                             col_then_off=int((d.offroad&d[COL]).sum()),off_then_col=int((d.collision&d[OFF]).sum()),**stats))
        for src,dst in itertools.combinations(GROUPS,2):
            q=t[src].first_native.to_numpy()
            u=t[dst].first_native.to_numpy()
            for code,mask in [('all',np.ones(len(q),bool)),('short',~t[src].long),('long',t[src].long)]:
                mat=np.bincount(q[mask]*3+u[mask],minlength=9).reshape(3,3)
                for i,j in itertools.product(range(3),repeat=2):
                    switches.append(dict(cohort=cohort,source=src,destination=dst,band=code,n=int(sum(mask)),
                                 source_event=i,destination_event=j,vehicles=mat[i,j]))
        for mode in (OFF,'offroad'):
            src=t['B'][mode]
            d=t['D'][mode]&~src
            p=t['Dplus'][mode]&~src
            either=d|p
            overlap.append(dict(mode=mode,cohort=cohort,B=src.sum(),D=t['D'][mode].sum(),Dplus=t['Dplus'][mode].sum(),
                                added_D=d.sum(),added_Dplus=p.sum(),lost_D=(src&~t['D'][mode]).sum(),lost_Dplus=(src&~t['Dplus'][mode]).sum(),
                                only_D=(d&~p).sum(),only_Dplus=(~d&p).sum(),intersection=(d&p).sum(),union=either.sum(),
                                jaccard=(d&p).sum()/either.sum()))
            if cohort=='pooled':
                for c,s,k in t['B'].index[either]:
                    for g in ('D','Dplus'):
                        ix=(c,s,k)
                        active=(d if g=='D' else p).at[ix]
                        if not active: continue
                        l=t[g].loc[ix]
                        to=int(l.first_offroad_tick)
                        ref=t['B'].loc[ix]
                        alt=local(views[g,c][s,k],to)
                        base=local(views['B',c][s,k],to)
                        row=dict(cohort=c,scenario_id=s,track_id=k,group=g,mode=mode,
                                 both_new=bool((d&p).at[ix]),initial_distance=l.start_goal_distance,t=to,
                                 incident_before_offroad=bool(l[COL]),B_ended_early=not base['comparable'],
                                 B_incident_by_t=bool(0<=ref.first_incident_tick<=to),
                                 reset_event=int(l.reset_event),known_speed_scene=(c,s) in special)
                        exceptions=SPECIAL[(SPECIAL.cohort==c)&(SPECIAL.scenario_id==s)]
                        row['known_velocity_jump_local']=bool(exceptions.tick.between(to-9,to+1).any())
                        row.update(alt)
                        row.update({'B_'+key:v for key,v in base.items()})
                        changes.append(row)
    pd.DataFrame(switches).to_csv(OUT/'first_switches.csv',index=False)
    results=pd.DataFrame(rows)
    results.to_csv(OUT/'first_counts.csv',index=False)
    pd.DataFrame(overlap).to_csv(OUT/'new_offroad_overlap.csv',index=False)
    df=pd.DataFrame(changes)
    df.to_csv(OUT/'new_offroad_vehicles.csv',index=False)
    print(results.to_string(index=False))
    print(pd.DataFrame(overlap).round(3).to_string(index=False))
    return df,data


def local_summary(df):
    rows=[]
    for (mode,g),d in df.groupby(['mode','group']):
        special=d.critical_start|d.known_speed_scene|d.speed_outlier|d.reentry_near|(d.reset_event!=0)
        pair=(d.t>=10)&~d.B_ended_early&~d.B_incident_by_t&~d.incident_before_offroad
        for case,m in [('all',d.comparable),('same_tick',pair),('non_special',pair&~special),('turn',pair&d.turn),
                       ('both_new',pair&d.both_new),('single_new',pair&~d.both_new)]:
            x=d[m]
            r=dict(group=g,mode=mode,case=case,n=len(x),n_b_ended_early=x.B_ended_early.sum(),
                   n_b_incident_by_t=x.B_incident_by_t.sum(),n_previous_collision=x.incident_before_offroad.sum(),
                   n_early=(x.t<10).sum(),n_reset_incident=(x.reset_event!=0).sum(),
                   n_missing_initial_margin=x.margin_start.isna().sum(),n_initial_critical=x.critical_start.sum(),
                   n_known_speed=x.known_speed_scene.sum(),n_known_speed_near=x.known_velocity_jump_local.sum(),n_speed_outlier=x.speed_outlier.sum(),
                   n_return=x.reentry_near.sum(),n_return_overlap=x.return_overlap_near.sum(),n_return_t=x.reentry_t.sum())
            for field in ['v_start','speed_minus10','speed_minus5','speed_minus3','v_t','steer_minus10','steer_minus5','steer_minus3',
                          'steering_t','heading_change_t','has_steer','steer_lead','peak_lead','steer_peak','margin_minus10',
                          'margin_minus5','margin_minus3','margin_t','curvature_minus5','curvature_max','neighbors_minus5',
                          'neighbors_t','turn','turn_v','turn_steer_delay_s','turn_already_visible']:
                for prefix in ('','B_'):
                    y=x[prefix+field].astype(float)
                    if field.startswith('steer_minus') or field in ('steering_t','heading_change_t'): y=y.abs()
                    r[prefix+field+'_n']=y.count()
                    r[prefix+field+'_median']=y.median() if y.count() else np.nan
                    r[prefix+field+'_mean']=y.mean()
                a,b=x[field].astype(float),x['B_'+field].astype(float)
                if field.startswith('steer_minus') or field in ('steering_t','heading_change_t'): a,b=a.abs(),b.abs()
                both=a.notna()&b.notna()
                r[field+'_pairs']=both.sum()
                r[field+'_delta_mean']=(a-b).mean()
                r[field+'_higher']=(a>b).sum()
            rows.append(r)
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'new_offroad_summary.csv',index=False)
    print(out[['group','mode','case','n','v_t_mean','B_v_t_mean','speed_minus5_mean','B_speed_minus5_mean',
               'margin_minus5_mean','B_margin_minus5_mean','n_initial_critical','n_known_speed','n_return']].round(3).to_string(index=False))


if __name__=='__main__':
    frame,cohorts=frame_stats()
    local_summary(frame)
