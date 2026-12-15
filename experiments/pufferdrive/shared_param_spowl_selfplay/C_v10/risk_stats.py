"""Paired analysis of M5 descent directions. Compute differences within each snapshot first."""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from common_sp import atomic_write_json
from C_v9.intervention_stats import Cluster, cosine, norms, merge, SEED, DRAWS
OUT=ROOT/'analysis/risk'
STORE=ROOT/'artifacts/risk'
SPEC=json.loads((ROOT/'configs/risk.json').read_text())
assert DRAWS==SPEC['paired_draws'] and SEED==SPEC['seed']
MODELS=tuple(SPEC['models'])
DIRS=SPEC['directions']
POPS=['natural','clean_frame','enriched']
GROUPS=[p+x for p in POPS for x in ('','_short_mid','_long')]
PROTOS=['common','own']
LOW=['cost','incident','frames','collision','offroad']
HIGH=['safe','speed','progress_m','progress_mps','nohit_timeout','reached']
COLS=[*LOW,*HIGH]
BOOT=['incident','cost','safe','nohit_timeout','speed','progress_m','progress_mps','collision','offroad']
EXTRAS=['enriched_t'+str(t) for t in [1,2,10,20,30]]


def write(name,rows):
    frame=pd.DataFrame(rows)
    temp=OUT/(name+'.tmp')
    frame.to_csv(temp,index=False,float_format='%.12g')
    temp.replace(OUT/(name+'.csv'))
    return frame


def load(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def read_all(model,rows):
    paths=sorted(STORE.glob(model+'_*.pt'))
    chunks=[load(path) for path in paths]
    assert chunks and all(chunk['name']==model for chunk in chunks)
    assert np.array_equal(np.concatenate([chunk['ids'] for chunk in chunks]),rows.snapshot.to_numpy())
    active=np.concatenate([chunk['active'] for chunk in chunks])
    assert np.array_equal(active,rows.controlled_agents.to_numpy())
    stats=json.loads((OUT/(model+'_timing.json')).read_text())
    stats['chunk_seconds']=sum(item['seconds'] for item in chunks)
    stats.update(world_steps=0,forks=0,agent_steps=0,grad_seconds=0.)
    data={}
    for protocol in PROTOS:
        stats['grad_seconds']+=sum(x[protocol+'_timing'] for x in chunks)
        d=data[protocol]=merge([x[protocol] for x in chunks])
        for arm,enabled in d['executed'].items():
            valid=enabled*d['outcomes'][arm]['steps']
            stats['world_steps']+=int(valid.sum())
            stats['agent_steps']+=int(valid@active)
            stats['forks']+=int(enabled.sum())
    return data,stats


def change(new,old):
    # Gains > 0 denote fewer bad outcomes, extra safe arrivals, higher speed/progress,
    # or *additional* no-incident timeouts. The latter is an increase, not a benefit.
    return {k:(new[k].astype(float)-old[k])*(-1 if k in LOW else 1) for k in COLS}


def difference(l,r):
    return {k:l[k]-r[k] for k in COLS}


def extract(d,head):
    base=d['outcomes']['base']
    new=d['outcomes'][head]
    ok=norms(d['actions'][head]-d['actions']['base'])>0
    rand={k:np.where(ok,(d['outcomes']['rand0'][k].astype(float)+d['outcomes']['rand1'][k])/2,base[k]) for k in COLS}
    gradlen=norms(d['grad'][head])
    blocked=(~ok)&(gradlen>SPEC['min_gradient_norm'])
    norm=norms(d['actions'][head]-d['actions']['base'])
    assert np.all(np.abs(norm[ok]-SPEC['radius'])<1e-6) and np.all(norm[~ok]==0)
    return dict(feasible=ok,blocked=blocked,norm=gradlen,actor=change(new,base),random=change(new,rand))


def counts(g,mask):
    inc=g['incident'][mask]
    safe=g['safe'][mask]
    tout=g['nohit_timeout'][mask]
    assert np.allclose(inc,safe+tout)
    return dict(avoid=int((inc>0).sum()),added=int((inc<0).sum()),net_avoid=int(inc.sum()),
                net_safe=int(safe.sum()),extra_timeout=int(tout.sum()),
                added_timeout=int((tout>0).sum()),removed_timeout=int((tout<0).sum()),
                timeout_after_rescue=int(((inc>0)&(tout>0)).sum()))


def pair_summary(c,mask,metric,keys=BOOT):
    return c.summarize(mask,metric,keys)


def comparisons(c,scope,mask,protocol,name,head,e):
    left,right=name.split('-')
    l=e[left,protocol,head]
    r=e[right,protocol,head]
    for common in (False,True):
        use=mask & (l['feasible']&r['feasible']) if common else mask
        for baseline in ['actor','random']:
            gain=difference(l[baseline],r[baseline])
            row=pair_summary(c,use,gain)
            yield dict(protocol=protocol,scope=scope,comparison=name,head=head,
                       comparison_base=baseline,paired_feasible=common,
                       net_avoid_diff=gain['incident'][use].sum(),net_safe_diff=gain['safe'][use].sum(),
                       **row)


def extract_rows(d,protocol,model):
    records=[]
    for key,events in d['outcomes'].items():
        a=d['actions'][key]
        data=dict(protocol=protocol,model=model,arm=key,accel=a[:,0],steering=a[:,1],
                  executed=d['executed'][key],**events)
        if key in d['grad']:
            data.update(grad_accel=d['grad'][key][:,0],grad_steering=d['grad'][key][:,1],
                        prediction=d['values'][key])
        records.append(pd.DataFrame(data))
    return records


def main():
    start=time.perf_counter()
    rows=pd.read_csv(ROOT.parent/'C_v9/analysis/interventions/snapshots.csv',dtype={'scenario_id':str},float_precision='round_trip')
    assert len(rows)==2527 and not rows.duplicated(['scenario_id','track_id','tick']).any()
    c=Cluster(rows)
    scopes={k:c.scopes[k] for k in GROUPS+EXTRAS}
    dist=rows.start_goal_distance.to_numpy()
    for lo,hi in ((0,25),(25,50),(50,100),(100,150),(150,200),(200,np.inf)):
        scopes[f'natural_{lo}_{hi}']=scopes['natural']&(dist>=lo)&(dist<hi)
    times=[]
    data={}
    for name in MODELS:
        ds,profile=read_all(name,rows)
        times.append(profile)
        for protocol in PROTOS:
            d=ds[protocol]
            data[name,protocol]=d
            # Exact control and matched-random replay on the common path.
            if protocol=='common':
                for arm in ['base','rand0','rand1']:
                    ref=data[MODELS[0],protocol]
                    np.testing.assert_array_equal(ref['actions'][arm],d['actions'][arm])
                    for field,y in d['outcomes'][arm].items():
                        np.testing.assert_array_equal(ref['outcomes'][arm][field],y)
    write('timing',times)
    keys=['snapshot','scenario_id','track_id','tick','start_goal_distance','natural','enriched','clean_frame','pre_steps']
    raw=pd.concat([q.join(rows[keys]) for (name,path),d in data.items() for q in extract_rows(d,path,name)],ignore_index=True)
    raw.to_csv(STORE/'decisions.csv.gz',index=False,float_format='%.10g')
    common=data[MODELS[0],'common']['outcomes']['base']
    bad_safe=common['safe']!=rows.reference_safe.to_numpy()
    bad_cost=np.abs(common['cost']-rows.reference_G.to_numpy())>1e-6
    discrepancy=rows[keys+['reference_safe','reference_G']].copy()
    discrepancy['fork_safe']=common['safe']
    discrepancy['fork_G']=common['cost']
    write('control_discrepancy',discrepancy[bad_safe|bad_cost])
    gaps=[]
    vid=['scenario_id','track_id']
    for model,(branch,k) in SPEC['models'].items():
        csv=ROOT/branch/'evaluations'/str(k)/'default_actor_all_vehicles.csv'
        ref=pd.read_csv(csv,dtype={'scenario_id':str},float_precision='round_trip')
        fork=rows.loc[rows.natural,keys].copy()
        rec=data[model,'own']['outcomes']['base']
        for col in ('safe','cost','incident'):
            fork[col]=rec[col][rows.natural.to_numpy()]
        fork=fork.merge(ref[[*vid,'safe_success','incident','g0']],on=vid,suffixes=('','_closed'),
                        how='outer',indicator=True,validate='one_to_one')
        assert len(fork)==1802 and (fork._merge=='both').all()
        fork['model']=model
        bad=(fork['safe']!=fork['safe_success'])|(fork['incident']!=fork['incident_closed'])|(abs(fork.cost-fork.g0)>1e-6)
        gaps.append(fork[bad])
    write('own_discrepancy',pd.concat(gaps,ignore_index=True))
    effects,feasible,paired,gradients,controls,decompose=[],[],[],[],[],[]
    e={(name,path,h):extract(d,h) for (name,path),d in data.items() for h in DIRS}
    for scope,sel in scopes.items():
        main_scope=scope in GROUPS
        for (name,path),d in data.items():
            if main_scope:
                base=d['outcomes']['base']
                rand={k:(d['outcomes']['rand0'][k].astype(float)+d['outcomes']['rand1'][k])/2 for k in COLS}
                for arm,values in [('actor',base),('random',rand)]:
                    controls.append(dict(scope=scope,model=name,protocol=path,arm=arm,
                        **pair_summary(c,sel,{k:values[k] for k in COLS})))
            for h in DIRS:
                fixed=dict(scope=scope,protocol=path,model=name,head=h)
                item=e[name,path,h]
                chosen=item['feasible']&sel
                used=int(chosen.sum())
                within=scope in POPS or main_scope and h=='P'
                row=pair_summary(c,sel,item['actor'],BOOT if main_scope else ())
                extra=pair_summary(c,sel,item['random'],BOOT if main_scope else ())
                row.update({'vs_random_'+k:v for k,v in extra.items() if k not in ('n','n_scenes')})
                row.update(**counts(item['actor'],sel))
                row.update(enabled=used,blocked=int(item['blocked'][sel].sum()),
                           tiny=int((item['norm'][sel]<=SPEC['min_gradient_norm']).sum()),fraction=float(chosen.sum()/sel.sum()))
                for key in ('base',h):
                    prefix='anchor_' if key=='base' else 'new_'
                    row.update({prefix+k:float(d['outcomes'][key][k][sel].mean()) for k in COLS})
                effects.append(dict(**fixed,**row))
                if main_scope:
                    for baseline in ('actor','random'):
                        subset=pair_summary(c,chosen,item[baseline],BOOT if within else ())
                        feasible.append(dict(**fixed,ref=baseline,**subset))
                cos=cosine(d['grad'][h],d['grad']['P'])
                gradients.append(dict(**fixed,mean_norm=float(item['norm'][sel].mean()),
                    p50_norm=float(np.median(item['norm'][sel])),p95_norm=float(np.percentile(item['norm'][sel],95)),
                    cos_P=float(np.nanmean(cos[sel])) if np.isfinite(cos[sel]).any() else np.nan,
                    fraction=used/sel.sum(),raw_mean=float(d['values'][h][sel].mean())))
        if main_scope:
            for path in PROTOS:
                for h in DIRS:
                    for comp in SPEC['paired']:
                        paired.extend(comparisons(c,scope,sel,path,comp,h,e))
                        if h=='P' and path=='common':
                            l,r=(e[name,path,h] for name in comp.split('-'))
                            f1,f0=l['feasible'],r['feasible']
                            chunks={'joint':f1&f0,'left_only':f1&~f0,'right_only':~f1&f0}
                            diff=difference(l['actor'],r['actor'])
                            assert not any(np.any(x[~(f0|f1)]) for x in diff.values())
                            for k,part in chunks.items():
                                contribution={label:value*part for label,value in diff.items()}
                                decompose.append(dict(scope=scope,protocol=path,comparison=comp,coverage=k,
                                    available=int((sel&part).sum()),net_avoid=int(diff['incident'][sel&part].sum()),
                                    net_safe=int(diff['safe'][sel&part].sum()),**pair_summary(c,sel,contribution)))
        print('M5 paired',scope,round(time.perf_counter()-start,1),flush=True)
    write('controls',controls)
    write('coverage_attribution',decompose)
    write('effects',effects)
    write('feasible',feasible)
    write('paired',paired)
    write('gradients',gradients)
    summary={k:sum(r[k] for r in times) for k in ['world_steps','agent_steps','forks','chunk_seconds','grad_seconds','setup_seconds','last_invocation_seconds']}
    first=scopes['natural']
    summary.update(stats_seconds=time.perf_counter()-start,peak_MiB=max(r['peak_torch_MiB'] for r in times),
                   snapshots=len(rows),natural_safe_diff=int(bad_safe[first].sum()),
                   natural_cost_diff=int(bad_cost[first].sum()),natural_reference_safe=int(rows.reference_safe[first].sum()),
                   natural_replay_safe=int(common['safe'][first].sum()),all_safe_diff=int(bad_safe.sum()),all_cost_diff=int(bad_cost.sum()))
    atomic_write_json(OUT/'summary.json',summary)
    print('M5 statistics complete',summary)


if __name__=='__main__':
    main()
