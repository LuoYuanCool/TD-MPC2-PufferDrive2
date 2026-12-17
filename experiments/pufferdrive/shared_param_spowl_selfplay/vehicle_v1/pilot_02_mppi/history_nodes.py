"""Read-only vehicle_v1 first-round chronology, PID alignment and 300K paired counts."""
import json, itertools
import pandas as pd
import numpy as np
import torch
from history_replay import ROOT, OLD, OUT, SETS, GROUPS, paths, lines

TRUTH=['safe_success','incident','dnf']
KEY=['scenario_id','track_id']
NODES=tuple(range(200000,300001,10000))
FIELDS=['safe_success_rate','incident_rate','dnf_rate','collision_rate','offroad_rate',
        'long_safe_rate','long_dnf_rate','events_per_km','average_speed','long_stationary_rate','longitudinal_saturation_rate']
E = 'vehicle_v1/pilot_01'


def validate(g,c,n,meta):
    q=OLD/g/'checkpoints'/f'step-{n:08}.pt'
    cp=torch.load(q,weights_only=False,map_location='cpu',mmap=True)
    spec=json.loads((OLD/g/'configs/resolved.json').read_text())
    for x in (spec,cp['spec']):
        assert x['experiment']==E and (x['group'],x['method'],x['seed'])==(g,('B' if g=='B' else 'D'),1)
        assert (x['reward_bptt'],x['risk_bptt'],x['event_depth_supervision'],x['online_mppi'])==(True,g!='B',g=='Dplus',False)
    assert (cp['experiment'],cp['group'],cp['gradient_updates'],cp['readout']['updates'])==(E,g,n,n)
    assert meta['checkpoint']==meta['background_checkpoint']==str(q)
    assert (meta['experiment'],meta['group'],meta['step'],meta['checkpoint_updates'],meta['cohort'])==(E,g,n,n,c)
    assert (meta['policy'],meta['condition_mode'],meta['evaluation_seed'],meta['training_seed'])==('actor_only','default',20261119,1)


def fleet(path,c):
    x=pd.read_csv(path,dtype={'scenario_id':str}).set_index(KEY).sort_index()
    f=pd.read_csv(ROOT.parent/'manifests'/f'{c}.csv',dtype={'scenario_id':str}).set_index(KEY).sort_index()
    assert x.index.is_unique and x.index.equals(f.index) and x.map_id.nunique()==256
    assert x.is_target.equals(f.is_target) and x.starts_inside_goal_radius.equals(f.starts_inside_goal_radius)
    np.testing.assert_allclose(x.start_goal_distance,f.initial_distance,atol=1e-5,rtol=0.)
    assert np.array_equal(x.map_id,f.map_id) and np.array_equal(x.agent_slot,f.slot)
    assert (x[TRUTH].sum(axis=1)==1).all() and (x.incident==(x.offroad|x.collision)).all()
    assert (x.safe_success==(x.success&~x.incident)).all() and (x.dnf==(x.timeout&~x.incident)).all()
    assert (x.incident==(x.first_incident_tick>=0)).all()
    x['long']=x.start_goal_distance>=100
    assert x.long.equals(f.is_long)
    return x


def summarize(x):
    z=x[x.long]
    u=x[~x.long]
    target=x[x.is_target&~x.starts_inside_goal_radius]
    ans=dict(n_vehicles=len(x),n_scenes=x.map_id.nunique(),long_n=len(z),long_safe=z.safe_success.sum(),long_safe_rate=z.safe_success.mean(),
             long_dnf=z.dnf.sum(),long_dnf_rate=z.dnf.mean(),short_safe_rate=u.safe_success.mean(),short_dnf_rate=u.dnf.mean(),
             short_incident_rate=u.incident.mean(),target_outside_n=len(target),target_outside_safe=target.safe_success.sum(),
             target_outside_safe_rate=target.safe_success.mean(),distance_km=x.distance_m.sum()/1e3,
             events_per_km=(x.collision_events.sum()+x.offroad_events.sum())/(x.distance_m.sum()/1e3),
             average_speed=x.average_speed.mean(),longitudinal_saturation_rate=x.longitudinal_saturation_frames.sum()/x.episode_length.sum())
    for name in TRUTH+['collision','offroad','long_stationary']:
        ans['n_'+name]=x[name].sum()
        ans[name+'_rate']=x[name].mean()
    return ans


def train(g):
    src={x['gradient_updates']:x for x in lines(g,'training')}
    feedback=pd.DataFrame(lines(g,'feedback')).set_index('at')
    m1=pd.DataFrame(lines(g,'m1')).set_index('step')
    m1=m1.reindex(list(src))
    assert (m1.lambda_eff>=0).all()
    out=[]
    for k in NODES:
        lo=k-10000
        tr=src[k]
        pid=tr['pid_post']
        p=tr['metrics']
        stats=m1.loc[lo+2000:k]
        f=feedback.loc[lo+1:k]
        def change(key):
            return pid[key]-src[lo]['pid_post'][key]
        assert len(stats)==5 and change('n')==10000
        assert stats.iloc[-1].p_obs==p['p_obs']==f.iloc[-1].p_obs
        assert stats.iloc[-1].budget==p['d_k']*154/2048
        assert abs(p['lambda_eff']-f.iloc[-1].lambda_eff)<1e-12
        v=np.dot(f.new_rate,f.new_vehicles)
        row=dict(group=g,step=k,train_new_incidents=int(round(v)),train_new_vehicles=f.new_vehicles.sum(),
                 train_new_incident_rate=v/f.new_vehicles.sum(),train_latest_2048_rate=p['p_obs'],train_ema=p['ema_cost']*154/2048,
                 nominal_budget=p['d_k']*154/2048,pid_at=int(p['at']),pid_I=p['I'],lambda_eff=p['lambda_eff'],lambda_pid=p['lambda_pid'],
                 pid_refreshes=len(f),pid_beta=p['beta'],lambda_eff_mean=change('sum_lam')/change('n'),lambda_active=change('active')/change('n'),
                 over_budget=change('violations')/change('n'),grad_samples=len(stats),entropy=p['pi_entropy'])
        for col in ['reward_applied','safety_applied','safety_temporal_applied','safety_temporal','safety_if_full_increment',
                    'cos_selected','cos_safety_full_stop','grad_norm','adam_step','scale']:
            row[col]=stats[col].mean()
        row['weighted_increment_over_reward']=(stats.safety_temporal_applied/stats.reward_applied).mean()
        out.append(row)
    return out


def transition_tables(data):
    out=[]
    all_data={g:pd.concat({c:data[g,c,300000] for c in SETS},names=['cohort']) for g in GROUPS}
    assert [x.offroad.sum() for x in all_data.values()]==[86,174,177]
    for g,(both,p) in {'B':(27,632),'D':(27,625)}.items():
        x=all_data[g]
        assert len(x)==4511 and (x.offroad&x.collision).sum()==both
        s=x[x.is_target&~x.starts_inside_goal_radius]
        assert len(s)==736 and s.safe_success.sum()==p
    for c in (*SETS,'pooled'):
        for g,h in itertools.combinations(GROUPS,2):
            a,b=(all_data[j] if c=='pooled' else data[j,c,300000] for j in (g,h))
            assert a.index.equals(b.index)
            for band,mask in [('all',np.ones(len(a),bool)),('short',~a.long),('long',a.long)]:
                counts=a.loc[mask,TRUTH].to_numpy(int).T @ b.loc[mask,TRUTH].to_numpy(int)
                assert counts.sum()==sum(mask)
                if (c,g,h)==('pooled','B','D'):
                    if band=='all':
                        assert counts[2,0]==104 and counts[0,2]==34 and counts[1,0]==160 and counts[0,1]==190 and counts[2,1]==counts[1,2]==34
                    assert counts[:,0].sum()-counts[0].sum()==dict(all=40,short=-16,long=56)[band]
                for i,t in enumerate(TRUTH):
                    for j,u in enumerate(TRUTH):
                        out.append(dict(cohort=c,source=g,destination=h,band=band,n=int(sum(mask)),old=t,new=u,vehicles=counts[i,j]))
    pd.DataFrame(out).to_csv(ROOT/'transitions.csv',index=False)
    return all_data


def main():
    original=pd.concat([pd.read_csv(OLD/f'{name}.csv') for name in ('learning_curve','reevaluation')]).set_index(['group','cohort','step'])
    last5=pd.read_csv(OLD/'last_five.csv').set_index('group')
    rows=[]
    data={}
    for g in GROUPS:
        for c in SETS:
            for n in ((190000,*NODES) if c=='fixed' else (300000,)):
                source=paths(g,c,n)
                validate(g,c,n,json.loads((source/'default_actor.json').read_text()))
                x=data[g,c,n]=fleet(source/'default_actor_all_vehicles.csv',c)
                s=summarize(x)
                old=original.loc[g,c,n]
                assert old.gradient_updates==old.readout_updates==n
                for key,v in s.items():
                    if key in old:
                        assert np.isclose(old[key],v,atol=1e-8,rtol=1e-8),(g,c,n,key,old[key],v)
                if c=='fixed' and n==190000: continue
                if c=='fixed':
                    before=summarize(data[g,c,n-10000])
                    s.update({'delta10k_'+k:s[k]-before[k] for k in FIELDS})
                rows.append(dict(group=g,cohort=c,step=n,**s))
    tr=pd.DataFrame([row for g in GROUPS for row in train(g)]).merge(pd.read_csv(OUT/'replay.csv'),on=['group','step'],validate='1:1')
    raw=pd.DataFrame(rows)
    f=raw[raw.cohort=='fixed'].merge(tr,on=['group','step'],validate='1:1')
    assert len(f)==33
    val=f.set_index(['group','step']).drop(columns='cohort')
    delta=val.loc['D'].drop(columns=['pid_at'])-val.loc['B'].drop(columns=['pid_at'])
    delta=delta.assign(group='D-B',cohort='fixed').reset_index()
    pd.concat([f,delta],ignore_index=True).sort_values(['step','group']).to_csv(ROOT/'node_metrics.csv',index=False)
    rows=[]
    for g in (*GROUPS,'D-B'):
        rates=(val.loc[g] if g!='D-B' else delta.set_index('step')).loc[:,FIELDS]
        for lo,hi in ((260000,290000),(260000,300000),(300000,300000)):
            s=rates.loc[lo:hi].mean().to_dict()
            if g!='D-B' and (lo,hi)==(260000,300000):
                for k,v in last5.loc[g].items():
                    assert abs(v-s[k])<1e-9
            rows.append(dict(group=g,start=lo,stop=hi,**s))
    pd.DataFrame(rows).to_csv(OUT/'node_ranges.csv',index=False)
    combined=transition_tables(data)
    agg=[dict(cohort='pooled',group=k,step=300000,**summarize(t)) for k,t in combined.items()]
    pd.concat([raw[raw.step==300000],pd.DataFrame(agg)],ignore_index=True).dropna(axis=1,how='all').to_csv(OUT/'archive_endpoints.csv',index=False)
    print(f.loc[f.step>=260000,['step','group','n_incident','n_dnf','long_safe','n_offroad','train_new_incident_rate','train_latest_2048_rate','nominal_budget','pid_I','lambda_eff_mean','safety_temporal_applied','safety_if_full_increment','sat_long','sat_steer','recent_incident_life']].round(4).to_string(index=False))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(agg)[['group','n_vehicles','n_safe_success','n_dnf','n_incident','n_offroad','long_safe','target_outside_safe']].to_string(index=False))

if __name__=='__main__':
    main()
