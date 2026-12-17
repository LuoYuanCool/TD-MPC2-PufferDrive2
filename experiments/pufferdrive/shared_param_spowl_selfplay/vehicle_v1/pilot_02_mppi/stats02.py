"""Read-only analysis of atomically committed vehicle-level evaluation cells."""
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import sys,json,os
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tables'
OUT.mkdir(exist_ok=True)
SETS=['fixed','independent','fresh']
SEARCH=json.loads((ROOT/'configs/search.json').read_text())
N=SEARCH['bootstrap']['draws']
KEY=['scenario_id','track_id']
CHECK=['map_id','agent_slot','entity_index','start_goal_distance','is_target','starts_inside_goal_radius','reset_event','v0','v_base']
O=['safe','incident','dnf']
METRICS=O+['first_off','first_col','offroad','collision','long_stop','speed','km','segments','events_per_km','return_ddr']
DENOM=np.array([1 if m=='events_per_km' else 2 if m in ('km','segments') else 0 for m in METRICS])
FACTOR=np.array([100 if i<8 else 1 for i in range(len(METRICS))])
UNITS=['pp']*8+['m/s','km','segments','events/km','DDR']
def cell(k,c):
    g,j,m,s=k
    path=ROOT/'eval'/g/str(j)/c/(m+'_'+s)
    meta=json.loads((path/'summary.json').read_text())
    ident=meta['identity']
    assert [ident[i] for i in ('group','step','mode','scope','cohort')]==[g,j,m,s,c]
    cfg=json.loads((ROOT/'configs/frozen.json').read_text())
    assert ident['code']==cfg['files']
    frame=pd.read_csv(path/'vehicles.csv',dtype={'scenario_id':str}).set_index(KEY).sort_index()
    assert frame.index.is_unique and len(frame)==[1462,1471,1578][SETS.index(c)]
    frame['safe']=frame.safe_success; frame['first_off']=frame.first_event==2;frame['first_col']=frame.first_event==1
    assert (frame[O].sum(axis=1)==1).all() and (frame.incident==(frame.first_event!=0)).all()
    frame['long_stop']=frame.long_stationary; frame['speed']=frame.average_speed
    frame['km']=frame.distance_m/1000.;frame['segments']=frame.collision_events+frame.offroad_events
    frame['events_per_km']=frame.segments;frame['return_ddr']=frame.ddr_v4_return
    frame['out']=np.argmax(frame[O].to_numpy(dtype=int),axis=1)
    assert frame.safe.sum()==meta['summaries']['all_agents']['n_safe_success']
    return frame,meta,path

def div(a):
    x=a[...,:len(METRICS)]; den=a[...,len(METRICS)+DENOM]
    return np.divide(x,den,where=den>0,out=np.full_like(x,np.nan))*FACTOR

def calc(matrix,weights):
    total=matrix.sum(0); point=div(total)
    return point,div(weights@matrix),total[:8]

def load_comb(c,cs,info):
    rows={}
    for name,key in cs.items():
        d,meta,path=cell(key,c)
        if rows:pd.testing.assert_frame_equal(d[CHECK],next(iter(rows.values()))[CHECK])
        rows[name]=d
        info[c,name]=meta,path
    return rows

def collect(name,phase):
    old={'DA':('D',300000,'A','all'),'DS':('D',300000,'S','all')}
    if phase=='final':
        k=json.loads((ROOT/'budget.json').read_text())['end']
        return {**old,**{g+m:(g,k,m,'all') for g in ['T0','T1'] for m in ['A','S']}}
    if name=='fixed':
        old.update({'DR':('D',300000,'R','all'),'DT':('D',300000,'S','target')})
        old.update({'B'+m:('B',300000,m,'all') for m in 'ARS'})
    return old

def contrasts(phase,c):
    pairs=['DS-DA']
    if phase=='frozen':
        if c=='fixed':pairs+=['DR-DA','DS-DR','BR-BA','BS-BA','BS-BR','DT-DA','DS-DT','DA-BA','DS-BS']
    else:pairs+=['T1A-T0A','T0S-T0A','T1S-T1A','T1S-T0S','T1S-T0A','T0A-DA','T1A-DA']
    return pairs

def latency(info,phase):
    totals=[]; latency=[]; score=[]
    for (c,label),(meta,path) in info.items():
        t=pd.read_csv(path/'latency.csv')
        n=int(t.n.sum()); rows=int(t.computed_rows.sum())
        for tag,lo,hi in [('all',0,10000),('1-16',1,16),('17-32',17,32),('33-64',33,64),('65-96',65,96),('97-128',97,128),('129+',129,10000)]:
            for kind,size,ms,wall in [('proposal','actor_n','actor_forward_ms','actor_ms'),
                                     ('planner','n','model_ms','wall_ms'),('whole','actor_n',None,'decision_ms')]:
                z=t[(t[size]>0)&t[size].between(lo,hi)]
                if z.empty:continue
                l=dict(cohort=c,label=label,batch=tag,kind=kind,calls=len(z),vehicles=int(z[size].sum()),
                       seconds=z[wall].sum()/1000,vehicle_s=1000*z[size].sum()/z[wall].sum(),
                       p50_ms=z[wall].median(),p95_ms=z[wall].quantile(.95))
                model=z[ms] if ms else z.actor_forward_ms+z.model_ms
                latency.append(dict(**l,model_ms_p50=model.median(),model_ms_p95=model.quantile(.95)))
        totals.append(dict(label=label,cohort=c,actor_calls=len(t),actor_actions=int(t.actor_n.sum()),
           eligible=int(t.eligible.sum()),plan_batches=int((t.n>0).sum()),plans=n,padded_rows=rows,
           hidden_search=n*384,hidden_rescore=n*9,tail_queries=n*131,actual_hidden=rows*393,actual_tail=rows*131,
           wall_s=meta['seconds'],decision_s=t.decision_ms.sum()/1000,model_s=(t.actor_forward_ms+t.model_ms).sum()/1000,
           gpu_peak_mib=meta['gpu_peak_mb'],**{k:v for k,v in meta['planner'].items() if k in ('valid_n','fallback_n','replacements','accepted_n')}))
        if n:
            with np.load(path/'planning.npz') as p:
                assert n==len(p['valid'])
                win=(p['s_score']>p['base_s_score'])
                s=dict(label=label,cohort=c,scale=meta['scale'],risk_coeff_raw=meta['risk_cost_raw'],**meta['planner'])
                for side in ['R','S']:
                    s[side+'_avg_abs_gain']=float(abs(p[side+'_dr']).mean())
                    s[side+'_avg_abs_penalty']=float(abs(p[side+'_penalty']).mean())
                s.update(chosen_gain=float((p['r_score']-p['base_r_score']).mean()),
                         chosen_drisk=float((p['jp']-p['base_jp']).mean()),
                         chosen_net=float((p['s_score']-p['base_s_score']).mean()),
                         risk_up_given_S_up=float((p['jp'][win]>p['base_jp'][win]).mean()) if win.any() else np.nan,
                         best_better_than_base_but_fallback=int(((p['best_score']>p['base_score'])&~p['accept']).sum()))
                score.append(s)
    for k,v in [('cost',totals),('latency',latency),('scores',score)]:
        pd.DataFrame(v).to_csv(OUT/(phase+'_'+k+'.csv'),index=False)
    return pd.DataFrame(totals)

def summary(phase):
    info={}; results=[]; deltas=[]; tables=[]; raw=[]
    # Identical scene multiplicities across models and their subgroups.
    w=np.random.default_rng(SEARCH['bootstrap']['seed']).multinomial(256,np.full(256,1/256),size=N).astype(float)
    for c in SETS:
        rows=load_comb(c,collect(c,phase),info)
        a=next(iter(rows.values()))
        ids,sc=np.unique(a.index.get_level_values('scenario_id'),return_inverse=True)
        assert len(ids)==256
        masks={'all':np.ones(len(a),bool),'long':a.start_goal_distance>=100,'short':a.start_goal_distance<100,
               'target':a.is_target,'outside_target':a.is_target&~a.starts_inside_goal_radius,'peers':~a.is_target}
        for label,d in rows.items():
            raw.append(d.reset_index()[KEY+['map_id','is_target','starts_inside_goal_radius','start_goal_distance','first_event','first_incident_tick']+METRICS].drop(columns='events_per_km').assign(cohort=c,label=label))
        for pop,mask in masks.items():
            mask=np.array(mask)
            def basic(group):return dict(cohort=c,population=pop,label=group,n=int(mask.sum()))
            cells={}
            for label,d in rows.items():
                matrix=np.zeros((256,len(METRICS)+3))
                values=np.c_[d[METRICS].to_numpy(float),np.ones(len(a)),d.km,np.zeros(len(a))]
                np.add.at(matrix,sc[mask],values[mask])
                matrix[:,len(METRICS)+2]=1/256
                pt,bs,num=calc(matrix,w)
                cells[label]=pt,bs,num
                results.append({**basic(label),**dict(zip(METRICS,pt)),**{k+'_n':int(v) for k,v in zip(METRICS,num)}})
            effects={p:{p.split('-')[0]:1,p.split('-')[1]:-1} for p in contrasts(phase,c)}
            if phase=='final':effects['interaction']={'T1S':1,'T1A':-1,'T0S':-1,'T0A':1}
            for label,wts in effects.items():
                pt,bs,num=[sum(v*cells[k][i] for k,v in wts.items()) for i in range(3)]
                lo,hi=np.nanpercentile(bs,[2.5,97.5],axis=0)
                for j,k in enumerate(METRICS):
                    deltas.append(dict(**basic(label),metric=k,unit=UNITS[j],difference=pt[j],
                        net=int(num[j]) if j<len(num) else '',low=lo[j],high=hi[j]))
                if len(wts)==2:
                    new,old=[rows[k].loc[mask] for k in wts]
                    trans=np.bincount(old.out*3+new.out,minlength=9).reshape(3,3)
                    assert np.sum(trans)==mask.sum() and trans[:,0].sum()-trans[0].sum()==num[0]
                    tables.append(dict(**basic(label),**{k+'_to_'+l:int(trans[i,j]) for i,k in enumerate(O) for j,l in enumerate(O)},
                         col_to_off=int((old.first_col&new.first_off).sum()),off_to_col=int((old.first_off&new.first_col).sum()),
                         rescued=int(trans[1:,0].sum()),lost=int(trans[0,1:].sum())))
    out=[]
    for name,v in [('metrics',results),('paired',deltas),('transitions',tables),('vehicles',pd.concat(raw))]:
        z=pd.DataFrame(v)
        z.to_csv(OUT/(phase+'_'+name+'.csv'),index=False)
        out.append(z)
    return (*out[:3],latency(info,phase))
