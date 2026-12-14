"""C_v9 first-life deployment statistics, conditional on training Seed 1."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from evaluate import ROOT, V8, N_CARS, folder
from C_v7.analysis_cv7 import hist, stats, draws_for, DRAWS, SEED

SPEC = json.loads((ROOT/'configs/driving_analysis.json').read_text())
assert (DRAWS, SEED) == (SPEC['bootstrap']['n'],SPEC['bootstrap']['seed'])
GROUPS = ['R', *SPEC['design_order']]
STEPS = SPEC['nodes']
RATES = ['safe_success','success','incident','collision','offroad','timeout','dnf','route_completion',
         'long_stationary','repeat']
MEANS = ['average_speed','episode_length','distance_m','g0','episode_cost','post_cost','post_frames',
         'repeat_events','ddr_v4_return','task_return','native_return','collision_frames','offroad_frames']
RATIOS = {'collision_per_km': ('collision_events','distance_m',1000.),
          'offroad_per_km': ('offroad_events','distance_m',1000.),
          'collision_duration_frames': ('collision_frames','collision_events',1.),
          'offroad_duration_frames': ('offroad_frames','offroad_events',1.),
          'post_cost_per_incident_car': ('post_cost','incident',1.),
          'repeat_events_per_incident_car': ('repeat_events','incident',1.),
          'ttc_risk': ('risk_sum','episode_length',1.),
          'ttc_under_1s': ('ttc_under_1s_frames','episode_length',1.),
          'comfort': ('comfort_sum','episode_length',1.),
          'stationary_frame_rate': ('stationary_frames','episode_length',1.)}
FIELDS = RATES+MEANS+list(RATIOS)
KEYS = list(dict.fromkeys(RATES+MEANS+[q for a,b,_ in RATIOS.values() for q in (a,b)]))


def historical_costs(d, meta):
    """Reconstruct only newly requested event statistics from V8's full saved first lives."""
    with np.load(V8/meta['first_life']) as trace:
        start = np.flatnonzero(trace['tick']==0)
        end = np.r_[start[1:],len(trace['tick'])]
        for k in ('scenario_id','track_id'):
            np.testing.assert_array_equal(d[k].to_numpy(),trace[k][start])
        np.testing.assert_array_equal(end-start,d.episode_length.to_numpy())
        g, event = trace['G_c'],trace['event']
        first = np.minimum.reduceat(np.where(event!=0,np.arange(len(g)),len(g)),start)
        has = first<end
        np.testing.assert_array_equal(has,d.incident.to_numpy())
        d['g0'] = g[start]
        d['post_cost'] = np.r_[g,0.,0.][np.where(first+1<end,first+1,len(g))]
        d['post_frames'] = np.maximum(0,d.episode_cost-1)
        d['repeat_events'] = np.maximum(0,d.collision_events+d.offroad_events-1)


def load(cohort, group, step):
    historical = step==200000 or group=='R'
    if historical:
        src = 'D0' if step==200000 else 'A'
        path = folder(src,step,cohort,V8)
    else:
        src, path = group, folder(group,step,cohort)
    meta = json.loads((path/'default_actor.json').read_text())
    if ((meta['group'],meta['step'],meta['cohort'],meta['evaluation_seed'],meta['mode']) !=
        (src,step,cohort,SEED,'default_actor')):
        raise ValueError(f'Incorrect reference at {path}')
    csv = path/'default_actor_all_vehicles.csv'
    d = pd.read_csv(csv,dtype={'scenario_id':str},float_precision='round_trip')
    d['incident'] = d.collision | d.offroad
    if historical:
        historical_costs(d,meta)
    d['repeat'] = d.repeat_events.gt(0)
    d['timeout_never_3m'] = d.timeout & ~d.entered_3m
    d['timeout_after_3m'] = d.timeout & d.entered_3m
    if (len(d)!=N_CARS[cohort] or d.is_target.sum()!=256 or d.scenario_id.nunique()!=256 or
        not d.safe_success.eq(d.success & ~d.incident).all() or not d.g0.gt(0).eq(d.incident).all()
        or not d.timeout.eq(~d.success).all()):
        raise ValueError(f'First-life inconsistency {csv}')
    d = d.set_index(hist.KEY,verify_integrity=True).sort_index()
    d.attrs['source'] = str(csv.relative_to(ROOT.parent))
    return d


def full_fleet(cohort):
    # Every branch starts with exactly the C_v7-D@200K driving policy.
    common = load(cohort,'R',200000)
    results = {(g,200000):common for g in GROUPS}
    for group in GROUPS:
        for step in STEPS[1:]:
            if cohort!='fixed' and group=='R' and step!=300000:
                continue
            d=load(cohort,group,step)
            hist.paired_inputs(d,common,background=True)
            results[group,step]=d
    return results


def draw_stats(d, ids, draws):
    """Observed metrics in row 0, followed by 20k common whole-map resamples."""
    by_scene=np.zeros((len(ids),len(KEYS)+1))
    index=ids.get_indexer(d.index.get_level_values(0))
    np.add.at(by_scene[:,:-1],index,d[KEYS].to_numpy(float))
    np.add.at(by_scene[:,-1],index,1.)
    total=draws@by_scene
    v=np.empty((len(draws),len(FIELDS)))
    n=len(RATES)+len(MEANS)
    with np.errstate(invalid='ignore',divide='ignore'):
        v[:,:n] = total[:,:n]/total[:,-1:]
        v[:,:len(RATES)] *= 100
        for j,(a,b,scale) in enumerate(RATIOS.values(),start=n):
            v[:,j] = total[:,KEYS.index(a)]*scale/total[:,KEYS.index(b)]
    return v


def ci(draws):
    raw=draws[1:]
    valid=np.isfinite(raw)
    count=valid.sum(0)
    clean=valid.all(0)
    bounds=np.full((2,draws.shape[1]),np.nan)
    if clean.any():
        bounds[:,clean]=np.quantile(raw[:,clean],SPEC['bootstrap']['quantile'],axis=0,overwrite_input=True)
    for i in np.flatnonzero(~clean & (count>0)):
        bounds[:,i]=np.quantile(raw[valid[:,i],i],SPEC['bootstrap']['quantile'])
    return bounds[0],bounds[1],count


def interval(x):
    low,high,n=ci(x)
    return {k+'_'+suffix:value[i] for suffix,value in [('delta',x[0]),('low',low),('high',high),('draws',n)]
            for i,k in enumerate(FIELDS)}


def point(d,x):
    data=stats(d)
    for col in ['incident','repeat']:
        data['n_'+col] = int(d[col].sum())
        data[col+'_rate'] = d[col].mean()
    for col in ('g0','post_cost','post_frames','repeat_events','task_return','process_return','task_reward','process_discounted'):
        data[col]=d[col].mean()
    for col in ('repeat_events','post_frames'):
        data['total_'+col]=int(d[col].sum())
    for col in ('collision_frames','offroad_frames'):
        data['mean_'+col]=d[col].mean()
    for col in ('post_cost_per_incident_car','repeat_events_per_incident_car'):
        data[col]=x[0,FIELDS.index(col)]
    for i,col in enumerate(['safe_success','success','incident','collision','offroad','timeout','dnf']):
        low,high=np.nanquantile(x[1:,i],SPEC['bootstrap']['quantile'])
        data.update({col+'_rate_low':low/100,col+'_rate_high':high/100})
    return data


def paired_counts(a,b):
    out={}
    for k in ('safe_success','success','incident','collision','offroad'):
        row=hist.cross(a,b,k)
        out.update({k+'_'+dst:row[src] for dst,src in [('both','both'),('left_only','rescue'),('right_only','lost'),('neither','neither'),('net','net')]})
    return out


def aggregate(fleet,boot,cohort,scope,band,outputs):
    data={key:hist.dist(hist.scoped(d,scope),band) for key,d in fleet.items()}
    ref=data['R',200000]
    if ref.empty:
        return
    info=dict(cohort=cohort,scope=scope,band=band,n=len(ref),scenes=ref.index.get_level_values(0).nunique())
    dist={}
    for (g,k),d in data.items():
        if not ref.index.equals(d.index):
            raise ValueError(f'Unpaired scope in {cohort} {g} {scope} {band}')
        v=dist['R',k] if k==200000 and g!='R' else draw_stats(d,*boot)
        dist[g,k]=v
        row=dict(cohort=cohort,scope=scope,band=band,model=g,step=k,source=d.attrs['source'],**point(d,v))
        outputs['distance_strata'].append(row)
        if band=='all':
            outputs['learning_curve' if cohort=='fixed' else 'generalization'].append(row)
    # Every main effect and interaction uses contrasts of the same bootstrap draw.
    def compare(panel,kind):
        for name in SPEC['pairs']:
            a,b=name.split('-')
            if a not in panel or b not in panel:
                continue
            extra=paired_counts(data[a,300000],data[b,300000]) if kind=='endpoint' else {}
            outputs['paired_comparisons'].append(dict(**info,kind=kind,comparison=name,
                                                       **extra,**interval(panel[a]-panel[b])))
        for key,w in SPEC['effects'].items():
            effect=sum(c*panel[g] for c,g in zip(w,SPEC['design_order']))
            outputs['factorial_effects'].append(dict(**info,kind=kind,effect=key,**interval(effect)))

    compare({g:dist[g,300000] for g in GROUPS},'endpoint')
    # Time summaries for each group and all observed vehicle strata.
    complete=[g for g in GROUPS if (g,225000) in dist]
    for g in complete:
        path=np.array([dist[g,k][0] for k in STEPS])
        j=int(np.argmax(path[:,0]))
        row=dict(**info,model=g,peak_steps=','.join(str(k) for k,p in zip(STEPS,path[:,0]) if p==path[j,0]),
                 peak_safe_rate=path[j,0]/100,final_minus_peak_pp=path[-1,0]-path[j,0],
                 sd5_pp=np.std(path[:,0]),sd4_pp=np.std(path[1:,0]),sd3_pp=np.std(path[2:,0]))
        for n in (5,4,3):
            row[f'mean{n}_safe_rate']=np.mean(path[-n:,0])/100
        row['change_225_300_pp']=path[-1,0]-path[1,0]
        row['change_200_300_pp']=path[-1,0]-path[0,0]
        outputs['driving_stability'].append(row)
    for name in SPEC['late_metrics']:
        if name.startswith('mean'):
            n=int(name[-1])
            x={g:sum(dist[g,k] for k in STEPS[-n:])/n for g in complete}
        else:
            start=int(name.split('-')[1][:-1])*1000
            x={g:dist[g,300000]-dist[g,start] for g in complete}
        for g,v in x.items():
            outputs['late_mean'].append(dict(**info,model=g,kind=name,**interval(v)))
        # Full temporal contrasts for all fleet strata, plus both target populations.
        if scope=='all_agents' or band=='all':
            compare(x,name)


def compute():
    tables={k:[] for k in ('learning_curve','distance_strata','generalization','paired_comparisons',
                           'factorial_effects','driving_stability','late_mean')}
    for cohort in SPEC['cohorts']:
        fleet=full_fleet(cohort)
        boot=draws_for(fleet['R',200000])
        for scope in SPEC['scopes']:
            for band in SPEC['bands']:
                aggregate(fleet,boot,cohort,scope,band,tables)
            print(cohort,scope,'done',flush=True)
    return {k:pd.DataFrame(rows) for k,rows in tables.items()}


def save_tables(tables):
    for name,d in tables.items():
        target=(ROOT if name=='learning_curve' else ROOT/'analysis')/(name+'.csv')
        tmp=target.with_suffix('.partial')
        d.to_csv(tmp,index=False,float_format='%.10g')
        tmp.replace(target)
        print(target.name,len(d),flush=True)
