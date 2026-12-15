"""C_v10 fleet endpoints. A draw resamples whole scenes, retaining paired tracks, models and clocks."""
import json
from collections import defaultdict
from time import monotonic

import numpy as np
import pandas as pd

from evaluate import ROOT, EVAL_SEED, N_CARS, STEPS, folder
from C_v7.analysis_cv7 import hist, draws_for, DRAWS, SEED

SPEC=json.loads((ROOT/'configs/driving_analysis.json').read_text())
assert DRAWS==SPEC['bootstrap']['n'] and SEED==EVAL_SEED==SPEC['bootstrap']['seed']
GROUPS=SPEC['groups']
EXTERNAL=SPEC['external']
PAIRS=SPEC['contrasts']+[[g,'V8-A'] for g in GROUPS]
OUT=ROOT/'analysis'
RATES=['safe_success','success','incident','collision','offroad','timeout','dnf','route_completion']
MEANS=['average_speed','end_goal_distance','episode_cost','incident_seconds','distance_m',
       'ddr_v4_return','native_return','task_return','episode_length']
RATIOS={'collision_per_km':('collision_events','distance_m',1000.),
        'offroad_per_km':('offroad_events','distance_m',1000.),
        'collision_duration_s':('collision_frames','collision_events',.1),
        'offroad_duration_s':('offroad_frames','offroad_events',.1)}
FIELDS=RATES+MEANS+list(RATIOS)
KEYS=RATES+MEANS+['collision_events','offroad_events','collision_frames','offroad_frames']


def read(group,step,cohort='fixed'):
    root,src = {'V8-A':(ROOT.parent/'C_v8','A'), 'V9-D':(ROOT.parent/'C_v9','D')}.get(group,(ROOT,group))
    path=folder(src,step,cohort,root)
    meta=json.loads((path/'default_actor.json').read_text())
    if (meta['group'],meta['step'],meta['cohort'],meta['evaluation_seed'],meta['condition_mode'],
        meta['mode'],meta['dt'])!=(src,step,cohort,SEED,'default','default_actor',.1):
        raise ValueError(f'Unexpected evaluation metadata in {path}')
    if root==ROOT and (meta['experiment']!='C_v10' or meta['architecture']!='V9-D'):
        raise ValueError(f'Incompatible evaluation {path}')
    file=path/'default_actor_all_vehicles.csv'
    d=pd.read_csv(file,dtype={'scenario_id':str},float_precision='round_trip').set_index(hist.KEY,verify_integrity=True).sort_index()
    d['incident']=d.collision|d.offroad
    d['incident_seconds']=meta['dt']*d.episode_cost
    if (len(d)!=N_CARS[cohort] or d.is_target.sum()!=256 or d.index.get_level_values(0).nunique()!=256
          or not d.safe_success.eq(d.success&~d.incident).all() or not d.dnf.eq(d.timeout&~d.incident).all()
          or not d.timeout.eq(~d.success).all() or not (d.collision_frames+d.offroad_frames).eq(d.episode_cost).all()):
        raise ValueError(f'Wrong outcomes in {file}')
    if cohort=='fixed' and (sum(d.start_goal_distance>=100),sum(d.is_target&~d.starts_inside_goal_radius))!=(272,224):
        raise ValueError(f'Wrong subgroups in {file}')
    d.attrs.update(source=str(file.relative_to(ROOT.parent)),elapsed_seconds=meta['elapsed_seconds'])
    return d


def fleet(cohort):
    data={}
    if cohort=='fixed':
        common=read('shared',250000)
        data.update({(g,250000):common for g in GROUPS})
        data['V9-D',250000]=read('V9-D',250000)
        data['V9-D',275000]=read('V9-D',275000)
    for group in GROUPS+EXTERNAL:
        for step in (STEPS[1:] if cohort=='fixed' and group in GROUPS else [300000]):
            data[group,step]=read(group,step,cohort)
    ref=data['R',300000]
    for d in data.values():
        hist.paired_inputs(ref,d,background=True)
        np.testing.assert_allclose(d[['v0','w_progress','w_comfort','w_risk']],ref[['v0','w_progress','w_comfort','w_risk']],atol=1e-5,rtol=0.)
    return data


def draws(d,ids,weights):
    sums=np.zeros((len(ids),len(KEYS)+1))
    index=ids.get_indexer(d.index.get_level_values(0))
    assert (index>=0).all()
    np.add.at(sums[:,:-1],index,d[KEYS].to_numpy(float))
    np.add.at(sums[:,-1],index,1.)
    a=weights@sums
    with np.errstate(invalid='ignore',divide='ignore'):
        means=a[:,:len(RATES)+len(MEANS)]/a[:,-1:]
        means[:,:len(RATES)]*=100.
        ratios=[a[:,KEYS.index(k)]*scale/a[:,KEYS.index(j)] for k,j,scale in RATIOS.values()]
    return np.column_stack((means,*ratios))


def interval(v,n):
    x=v[1:]
    finite=np.isfinite(x)
    low=np.full(v.shape[1],np.nan)
    high=low.copy()
    good=finite.all(0)
    if good.any():
        low[good],high[good]=np.quantile(x[:,good],[.025,.975],axis=0,overwrite_input=True)
    for i in np.flatnonzero(~good&finite.any(0)):
        low[i],high[i]=np.quantile(x[finite[:,i],i],[.025,.975])
    out={key+'_'+suffix:values[i] for suffix,values in
         [('delta',v[0]),('low',low),('high',high),('draws',finite.sum(0))] for i,key in enumerate(FIELDS)}
    for key in RATES[:-1]:
        for suffix in ['delta','low','high']:
            out[key+'_net_'+suffix]=n*out[key+'_'+suffix]/100.
    return out


def point(d,v):
    r=hist.stats(d)
    r['n_incident']=int(d.incident.sum())
    r['incident_rate']=r['n_incident']/len(d)
    for i,k in enumerate(FIELDS):
        if k not in RATES:
            r[k]=v[0,i]
    q=np.nanquantile(v[1:,:len(RATES)],[.025,.975],axis=0)
    for i,k in enumerate(RATES):
        key=k+'_rate' if k!='route_completion' else k
        r[key+'_low'],r[key+'_high']=q[:,i]/100.
    return r


def paired_counts(x,y):
    return {k+'_'+suffix:value for k in RATES[:-1] for suffix,value in hist.cross(x,y,k).items()}


def status(d):
    assert (d.safe_success.astype(int)+d.incident.astype(int)+d.dnf.astype(int)).eq(1).all()
    return np.select([d.safe_success,d.incident],['safe','incident'],default='clean_timeout')


def changes(source,destination,x,y,info,outputs):
    assert x.index.equals(y.index)
    a,b=status(x),status(y)
    for i in ('safe','incident','clean_timeout'):
        for j in ('safe','incident','clean_timeout'):
            outputs['transition_matrices'].append(dict(**info,source=source,destination=destination,
                initial=i,final=j,count=int(((a==i)&(b==j)).sum()),source_n=int((a==i).sum())))


def process(f,boot,cohort,scope,band,outputs):
    data={key:hist.dist(hist.scoped(d,scope),band) for key,d in f.items()}
    ref=data['R',300000]
    if ref.empty:
        return
    info=dict(cohort=cohort,scope=scope,band=band,n=len(ref),scenes=ref.index.get_level_values(0).nunique())
    dist={}
    for (g,t),d in data.items():
        if not ref.index.equals(d.index):
            raise ValueError(f'Unpaired rows {g} {t} {info}')
        v=dist['R',t] if t==250000 and g not in ('R','V9-D') else draws(d,*boot)
        dist[g,t]=v
        row=dict(cohort=cohort,scope=scope,band=band,model=g,step=t,source=d.attrs['source'],**point(d,v))
        outputs['distance_strata'].append(row)
        if band=='all':
            outputs['learning_curve' if cohort=='fixed' else 'generalization'].append(row)
    def compare(panel,kind):
        for a,b in PAIRS:
            if a not in panel or b not in panel:
                continue
            extra={}
            if kind=='endpoint':
                x,y=data[a,300000],data[b,300000]
                extra=paired_counts(x,y)
                changes(b+'@300K',a+'@300K',y,x,info,outputs)
            outputs['paired_comparisons'].append(dict(**info,kind=kind,comparison=a+'-'+b,
                **extra,**interval(panel[a]-panel[b],len(ref))))
        interaction=sum(w*panel[k] for k,w in SPEC['interaction'].items())
        outputs['paired_comparisons'].append(dict(**info,kind=kind,comparison='(R-A)-(I-C)',
                                                   **interval(interaction,len(ref))))
    compare({g:dist[g,300000] for g in GROUPS+EXTERNAL},'endpoint')
    if cohort!='fixed':
        return
    for g in GROUPS:
        series=np.array([dist[g,t][0] for t in STEPS])
        row=dict(**info,model=g)
        for i,k in enumerate(FIELDS):
            v=series[:,i]
            if not np.isfinite(v).any():
                continue
            row.update({k+'_mean5':v[-5:].mean(),k+'_sd5':v[-5:].std(),
                        k+'_peak':np.nanmax(v),k+'_peak_steps':','.join(str(STEPS[j]) for j in np.flatnonzero(v==np.nanmax(v)))})
        outputs['driving_stability'].append(row)
    metrics={'mean5':{g:sum(dist[g,t] for t in STEPS[-5:])/5 for g in GROUPS}}
    for first,last in [(250000,275000),(275000,300000),(250000,300000)]:
        kind=f'{last//1000}K-{first//1000}K'
        metrics[kind]={}
        for g in GROUPS+['V9-D']:
            changes(f'{g}@{first//1000}K',f'{g}@{last//1000}K',data[g,first],data[g,last],info,outputs)
            metrics[kind][g]=dist[g,last]-dist[g,first]
    for name,panel in metrics.items():
        for g,val in panel.items():
            outputs['temporal_comparisons'].append(dict(**info,kind=name,model=g,**interval(val,len(ref))))
        if scope=='all_agents' and band in ('all','<100','≥100'):
            compare(panel,name)
    for t in (250000,275000):
        changes(f'V9-D@{t//1000}K',f'R@{t//1000}K',data['V9-D',t],data['R',t],info,outputs)
        outputs['paired_comparisons'].append(dict(**info,kind=f'{t//1000}K',comparison='R-V9-D',
            **paired_counts(data['R',t],data['V9-D',t]),**interval(dist['R',t]-dist['V9-D',t],len(ref))))


def save(frame,dest):
    tmp=dest.with_suffix('.partial')
    frame.to_csv(tmp,index=False,float_format='%.10g')
    tmp.replace(dest)


def compute():
    started=monotonic()
    outputs=defaultdict(list)
    for cohort in SPEC['cohorts']:
        f=fleet(cohort)
        boot=draws_for(f['R',300000])
        outcome=pd.concat({f'{g}@{t//1000}K':pd.Series(status(d),index=d.index) for (g,t),d in f.items()},axis=1)
        save(outcome.reset_index(),OUT/f'outcomes_{cohort}.csv')
        for scope in SPEC['scopes']:
            for band in SPEC['bands'] if scope=='all_agents' else ['all','<100','≥100']:
                process(f,boot,cohort,scope,band,outputs)
        print(cohort,'complete',round(monotonic()-started,1),'s',flush=True)
    tables={k:pd.DataFrame(v) for k,v in outputs.items()}
    for name,table in tables.items():
        save(table,(ROOT if name=='learning_curve' else OUT)/(name+'.csv'))
    hist.dump(OUT/'driving_timing.json',dict(seconds=monotonic()-started))
    return tables


if __name__=='__main__':
    compute()
