"""Reproduce the original 20,000-draw scene bootstrap, keeping vehicles and nodes paired."""
import itertools
import json
import numpy as np
import pandas as pd
from history_nodes import OLD,OUT,ROOT,GROUPS,SETS,NODES,fleet,paths
from history_frames import folder,validate

SEED=20261119
REPS=20000


def design(t):
    direct=dict(safe_success=t.safe_success,incident=t.incident,dnf=t.dnf,collision=t.collision,offroad=t.offroad,
                long_safe=t.long&t.safe_success,long_dnf=t.long&t.dnf,long_incident=t.long&t.incident,
                short_safe=(~t.long)&t.safe_success,short_dnf=(~t.long)&t.dnf,short_incident=(~t.long)&t.incident,
                designated_outside_safe=t.is_target&~t.starts_inside_goal_radius&t.safe_success,
                long_stationary=t.long_stationary)
    if 'first_event' in t:
        direct['first_offroad']=t.first_event==2
        direct['first_collision']=t.first_event==1
    bases={'all':np.ones(len(t)),'long':t.long,'short':~t.long,'outside_target':t.is_target&~t.starts_inside_goal_radius,
           'km':t.distance_m/1000}
    groups={k:'all' for k in direct}
    groups.update({k:'long' for k in ('long_safe','long_dnf','long_incident')})
    groups.update({k:'short' for k in ('short_safe','short_dnf','short_incident')})
    groups.update(designated_outside_safe='outside_target',average_speed='all',events_per_km='km')
    direct.update(average_speed=t.average_speed,events_per_km=t.collision_events+t.offroad_events)
    names=list(direct)
    g=pd.DataFrame({**direct,**bases},index=t.index,dtype=float).groupby(level='scenario_id',sort=True).sum()
    assert len(g)==256
    num=g[names].to_numpy()
    denom=g[[groups[n] for n in names]].to_numpy()
    return names,num,denom


def summarize(g_a,g_b,cohort,nodes,period,x,y,names,rows):
    for j,k in enumerate(names):
        unit={'average_speed':'m/s','events_per_km':'events/km'}.get(k,'pp')
        scale=100 if unit=='pp' else 1
        delta=x[:,j]-y[:,j]
        low,high=np.quantile(delta[1:],[.025,.975])
        rows.append(dict(cohort=cohort,comparison=f'{g_a}-{g_b}',period=period,
                         nodes=','.join(map(str,nodes)),metric=k,units=unit,left=scale*x[0,j],right=scale*y[0,j],
                         difference=scale*delta[0],ci_low=scale*low,ci_high=scale*high,
                         n_scenarios=256,draws=REPS,seed=SEED))


def main():
    rows=[]
    ends=[]
    reference=pd.read_csv(OLD/'paired.csv').set_index(['cohort','comparison','metric'])
    w=np.random.default_rng(SEED).multinomial(256,np.full(256,1/256),size=REPS).astype(float)
    w=np.vstack((np.ones((1,256)),w))
    for c in SETS:
        storage={}
        for g in GROUPS:
            for n in ((190000,*NODES) if c=='fixed' else (280000,290000,300000)):
                new=folder(g,c,n)
                if n==300000 or c=='fixed':
                    t=fleet(paths(g,c,n)/'default_actor_all_vehicles.csv',c)
                elif (new/'summary.json').is_file():
                    t=validate(g,c,n)
                else: continue
                if (new/'summary.json').is_file() and n==300000:
                    x=validate(g,c,n)
                    assert x.index.equals(t.index)
                    nm,a,b=design(x)
                    storage[g,'final']=w@a/(w@b)
                    if g=='B': end_names=nm
                names,a,b=design(t)
                storage[g,n]=w@a/(w@b)
                if n>190000 and (g,n-10000) in storage:
                    summarize(f'{g}@{n//1000}',f'{g}@{n//1000-10}',c,(n-10000,n),'adjacent',
                              storage[g,n],storage[g,n-10000],names,rows)
        for h,g in itertools.combinations(GROUPS,2):
            if (g,'final') in storage and (h,'final') in storage:
                summarize(g,h,c,(300000,),'first_order',storage[g,'final'],storage[h,'final'],end_names,ends)
            for n in NODES:
                if (h,n) not in storage or (g,n) not in storage: continue
                summarize(g,h,c,(n,),'single',storage[g,n],storage[h,n],names,rows)
                if n==300000 and (g,h) in [('D','B'),('Dplus','D')]:
                    for row in rows[-len(names):]:
                        metric=row['metric']+('_rate' if row['units']=='pp' else '')
                        key=(c,row['comparison'].replace('Dplus','D+').replace('-','−'),metric)
                        if key in reference.index:
                            chk=reference.loc[key]
                            assert max(abs(row[k]-chk[k]) for k in ('difference','ci_low','ci_high'))<1e-8,(row,chk)
            if c=='fixed':
                for p in [(260000,270000,280000,290000),(260000,270000,280000,290000,300000)]:
                    x,y=(np.mean([storage[m,j] for j in p],axis=0) for m in (g,h))
                    summarize(g,h,c,p,'node_mean',x,y,names,rows)
    df=pd.DataFrame(rows+ends)
    df.to_csv(OUT/'paired_history.csv',index=False)
    print(df.query("cohort=='fixed' and comparison=='D-B' and period=='node_mean' and metric in ('safe_success','long_safe','offroad')").round(3).to_string(index=False))


if __name__=='__main__':
    main()
