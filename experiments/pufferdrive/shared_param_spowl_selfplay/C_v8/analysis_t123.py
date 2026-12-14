"""Read-only T1–T3 analyses of saved first-life deployments and training telemetry."""
import argparse
import json

import numpy as np
import pandas as pd
from evaluate import ROOT, V7, cache, folder
from evaluate_extra import shared_path

SPEC=json.loads((ROOT/'configs/driving_analysis.json').read_text())
OUT=ROOT/'analysis/t123'
KEY=['scenario_id','track_id']
STEPS=(200000,275000,300000)
RANDOM=('default_random','mixed_random')
VARIANTS=('default_actor','mixed_actor',*RANDOM)
TICKS=(0,20,40,60)
EVENTS=('safe','collision','offroad','timeout')
EPS=1.e-6
TWO=('all','long')
MAIN=('all','long','<100','100–150','150–200','≥200')


def arrays(path):
    with np.load(path) as store:
        return {k:store[k] for k in store.files if k!='obs'}


def driving(path):
    data=pd.read_csv(path/'default_actor_all_vehicles.csv',dtype={'scenario_id':str},float_precision='round_trip')
    return data.set_index(KEY,verify_integrity=True).sort_index()


def bands(d):
    return {'all':np.ones(len(d),bool),'<25':d<25,'25–50':(d>=25)&(d<50),
            '50–100':(d>=50)&(d<100),'100–150':(d>=100)&(d<150),'150–200':(d>=150)&(d<200),
            '≥200':d>=200,'<100':d<100,'long':d>=100}


def ratio(n,d):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.divide(n,d)


def ci(row,values):
    for name,v in values.items():
        col=v[1:]
        finite=col[np.isfinite(col)]
        lo,hi=np.quantile(finite,[.025,.975]) if finite.size else (np.nan,np.nan)
        row.update({name:v[0],name+'_lo':lo,name+'_hi':hi,name+'_valid':finite.size})
    return row


def difference(a,b):
    return {k:a[k]-b[k] for k in a if k in b}


class Scenes:
    def __init__(self, reference, n_cars=1802):
        self.reference=reference
        self.ids=reference.index.get_level_values(0).unique().sort_values()
        self.n=n=len(self.ids)
        assert n==256 and len(reference)==n_cars
        spec=SPEC['bootstrap']
        self.w=np.ones((spec['replicates']+1,n))
        self.w[1:]=np.random.default_rng(spec['seed']).multinomial(n,np.full(n,1/n),size=spec['replicates'])

    def codes(self,ids):
        code=self.ids.get_indexer(ids)
        assert (code>=0).all()
        return code

    def aggregate(self,code,columns,boot=True):
        data=np.column_stack([np.bincount(code,weights=np.asarray(x,float),minlength=self.n) for x in columns])
        return (self.w@data if boot else data.sum(0,keepdims=True)).T

    def averages(self,scene,cols,w=None):
        if w is None:
            w=np.ones(len(scene))
        total,*sums=self.aggregate(self.codes(scene),[w,*[w*np.asarray(x) for x in cols.values()]])
        return dict(zip(cols,ratio(np.stack(sums),total)))

    def verify(self,data):
        assert self.reference.index.equals(data.index)
        assert np.array_equal(self.reference.start_goal_distance,data.start_goal_distance)


def prepare_task(group,step,cohort='fixed'):
    d=arrays(cache(group,step,cohort)/'task_predictions.npz')
    p=d.pop('probs').astype('float64')
    if not (np.allclose(p.sum(1),1.,atol=1e-6) and np.isfinite(p).all() and (p>=0).all()):
        raise ValueError('Invalid joint probabilities')
    safe=p[:,:90].sum(1)
    assert np.allclose(safe,d['p_safe'],atol=1e-6)
    assert np.allclose(p[:,:90]@(.99**np.arange(90)),d['score'],atol=1e-6)
    d['p_safe']=safe.clip(0,1)
    d['journey']=np.cumsum(d['tick']==0)-1
    k=d['true_class']
    d['actual_safe']=d['safe_success']
    assert np.array_equal(d['safe_success'],k<=90)
    for j,key in enumerate(EVENTS[1:],start=90):
        d['p_'+key]=p[:,j]
        d['actual_'+key]=k==j+1
    d['time_obs']=np.where(d['safe_success'],k,np.nan)
    d['time_pred']=ratio(p[:,:90]@np.arange(1,91),np.where(safe>EPS,safe,np.nan))
    d['time_error']=d['time_pred']-d['time_obs']
    return d


def calibration(scene,d,ix,meta,do_boot,bins,event_rows):
    col=lambda k:d[k][ix]
    s=scene.codes(col('scenario_id'))
    p=col('p_safe')
    y=col('safe_success').astype(float)
    abs_score=abs(col('score')-col('true_score'))
    lt=col('time_error')
    times=np.isfinite(lt)
    hi=p>=.8
    vhi=p>=.9
    hi_errors=hi*(1-y)
    vhi_errors=vhi*(1-y)
    gaps=[]
    for outcome in EVENTS:
        prob=col('p_'+outcome)
        actual=col('actual_'+outcome).astype(float)
        b=np.minimum((prob*10).astype(int),9)
        count=np.bincount(b,minlength=10)
        pred=np.bincount(b,weights=prob,minlength=10)
        obs=np.bincount(b,weights=actual,minlength=10)
        event_rows.append(dict(**meta,event=outcome,n=len(b),n_actual=int(actual.sum()),
                          predicted=prob.mean(),observed=actual.mean(),bias=(prob-actual).mean(),
                          brier=((prob-actual)**2).mean(),ece=abs(pred-obs).sum()/len(b)))
        for j in range(10):
            bins.append(dict(**meta,event=outcome,low=j/10,high=(j+1)/10,n=count[j],n_actual=int(obs[j]),
                             predicted=pred[j]/count[j] if count[j] else np.nan,
                             observed=obs[j]/count[j] if count[j] else np.nan))
        if outcome=='safe':
            gaps=[(p-y)*(b==j) for j in range(10)]
    n,ps,ys,bs,err,t_err,nt,h,hf,v,vf,*bin_sums=scene.aggregate(s,[np.ones(len(s)),p,y,(p-y)**2,
            abs_score,np.nan_to_num(abs(lt)),times,hi,hi_errors,vhi,vhi_errors,*gaps],boot=do_boot)
    values=dict(p_safe=ratio(ps,n),actual=ratio(ys,n),brier=ratio(bs,n),ece=ratio(np.abs(bin_sums).sum(0),n),
                score_mae=ratio(err,n),time_mae=ratio(t_err,nt),high_coverage=ratio(h,n),high_error=ratio(hf,h),
                very_high_coverage=ratio(v,n),very_high_error=ratio(vf,v))
    row=dict(**meta,n=len(s),n_vehicles=len(np.unique(col('journey'))),n_scenes=len(np.unique(s)),
             n_time=times.sum(),time_bias=lt[times].mean() if times.any() else np.nan,
             small_p_n=(p<=EPS).sum(),small_p_true_n=((p<=EPS)&(y==1)).sum(),
             n_high=hi.sum(),n_very_high=vhi.sum(),n_high_error=hi_errors.sum(),n_very_high_error=vhi_errors.sum(),
             predicted_score=col('score').mean(),observed_score=col('true_score').mean())
    if do_boot:
        ci(row,values)
    else:
        row.update({k:v[0] for k,v in values.items()})
    return row,values


def state_panel(d):
    ix=np.isin(d['tick'],TICKS)
    cols=['scenario_id','track_id','tick','start_goal_distance','speed','distance','progress_mps',
          'score','true_score','p_safe','safe_success']
    df=pd.DataFrame({k:d[k][ix] for k in cols})
    df['action_long'],df['steer']=d['action'][ix].T
    df['abs_steer']=df.steer.abs()
    df['brier']=(df.p_safe-df.safe_success)**2
    df['score_mae']=(df.score-df.true_score).abs()
    return df.set_index([*KEY,'tick'],verify_integrity=True).sort_index()


def panels(scene,frames,rows,contrasts):
    sets={'D150:300':[('D0',k) for k in range(150000,300001,25000)],
          'D275:300':[('D0',275000),('D0',300000)],'D200:300':[('D0',200000),('D0',300000)]}
    if ('C',300000) in frames:
        for step in SPEC['late']:
            sets[f'all@{step//1000}']=[(g,step) for g in SPEC['fixed_start']]
        for g in SPEC['fixed_start']:
            if g!='D0':
                sets[g+'_series']=[(g,k) for k in range(SPEC['fixed_start'][g],300001,25000)]
                for k in (200000,275000):
                    sets[f'{g}{k//1000}:300']=[(g,k),(g,300000)]
        for g,h in SPEC['contrasts']:
            sets[g+'-'+h]=[(h,300000),(g,300000)]
    cols=['distance','speed','progress_mps','action_long','steer','abs_steer','score','true_score',
          'p_safe','safe_success','brier','score_mae']
    for name,items in sets.items():
        common=frames[items[0]].index
        for model in items[1:]:
            common=common.intersection(frames[model].index)
        for tick in TICKS:
            index=common[common.get_level_values('tick')==tick]
            for band in MAIN:
                samples=[]
                for model in items:
                    f=frames[model]
                    x=f.loc[index]
                    x=x[bands(x.start_goal_distance.to_numpy())[band]]
                    u=f[f.index.get_level_values('tick')==tick]
                    u=u[bands(u.start_goal_distance.to_numpy())[band]]
                    meta=dict(panel=name,group=model[0],step=model[1],tick=tick,band=band,
                              n_active=len(u),n_common=len(x),n_common_scenes=x.index.get_level_values(0).nunique())
                    rows.append(dict(**meta,**x[cols].mean().to_dict(),**u[cols].mean().add_prefix('available_').to_dict()))
                    if len(items)==2 and len(x):
                        samples.append(scene.averages(x.index.get_level_values(0),{k:x[k] for k in cols}))
                if len(samples)==2:
                    contrasts.append(ci(dict(panel=name,tick=tick,band=band,n_common=len(x)),
                                        difference(samples[1],samples[0])))


def contrasts(groups):
    pairs=[]
    for g in groups:
        for k in (200000,275000):
            pairs.append(((g,300000),(g,k)))
    for a,b in SPEC['contrasts']:
        if a in groups:
            pairs.append(((a,300000),(b,300000)))
    return pairs


def compare(data,groups):
    rows=[]
    for (a,i),(b,j) in contrasts(groups):
        for key,x in data.items():
            g,t,*attrs=key
            if (g,t)!=(a,i):
                continue
            y=data.get((b,j,*attrs))
            if y is not None:
                rows.append(ci(dict(left=a,left_step=i,right=b,right_step=j,subset='/'.join(attrs)),difference(x,y)))
    return rows


def t1(scene,groups):
    frame_cache={}
    rows,bins,events,snap,diffs,replay=[],[],[],[],[],[]
    metric={}
    for g in groups:
        for k in range(SPEC['fixed_start'][g],300001,25000):
            print('T1',g,k,flush=True)
            d=prepare_task(g,k)
            initial=d['tick']==0
            ids=pd.MultiIndex.from_arrays([d[key][initial] for key in KEY],names=KEY)
            assert ids.sort_values().equals(scene.reference.index)
            if g=='D0':
                orig=driving(V7/'D/evaluations'/str(k))
                now=driving(folder(g,k))
                scene.verify(orig)
                scene.verify(now)
                flags=['safe_success','success','collision','offroad','timeout','episode_length']
                changes={key:int((orig[key]!=now[key]).sum()) for key in flags}
                replay.append(dict(group=g,step=k,n=len(now),**changes))
            frame_cache[g,k]=state_panel(d)
            for band,ix in bands(d['start_goal_distance']).items():
                for scope,selected in [('decision',ix),('initial',ix&initial)]:
                    meta=dict(group=g,step=k,scope=scope,band=band)
                    boot=band in TWO or (band in MAIN and g=='D0' and k in STEPS)
                    result,samples=calibration(scene,d,selected,meta,boot,bins,events)
                    rows.append(result)
                    if boot and k in STEPS:
                        metric[g,k,scope,band]=samples
    panels(scene,frame_cache,snap,diffs)
    return dict(calibration=rows,probability_bins=bins,event_calibration=events,paired_task=compare(metric,groups),
                matched_states=snap,paired_states=diffs,replay_comparison=replay)


def heldout(groups):
    rows,paired,bins,events=[],[],[],[]
    for cohort,n in [('independent',1691),('fresh',1843)]:
        scene=Scenes(driving(folder('D0',200000,cohort)),n)
        metric={}
        for group in groups:
            for step in (200000,300000):
                print('Holdout',cohort,group,step,flush=True)
                if group not in ('D0','C') and step==200000:
                    for scope in ('initial','decision'):
                        for band in TWO:
                            metric[group,step,scope,band]=metric['D0',step,scope,band]
                    continue
                d=prepare_task(group,step,cohort)
                init=d['tick']==0
                ids=pd.MultiIndex.from_arrays([d[key][init] for key in KEY],names=KEY)
                assert ids.sort_values().equals(scene.reference.index)
                scene.verify(driving(folder(group,step,cohort)))
                for band,ix in bands(d['start_goal_distance']).items():
                    for scope,selected in [('decision',ix),('initial',ix&init)]:
                        meta=dict(cohort=cohort,group=group,step=step,scope=scope,band=band)
                        result,samples=calibration(scene,d,selected,meta,band in TWO,bins,events)
                        rows.append(result)
                        if band in TWO:
                            metric[group,step,scope,band]=samples
        paired.extend(dict(cohort=cohort,**r) for r in compare(metric,groups))
    return dict(heldout_calibration=rows,heldout_paired=paired,heldout_bins=bins,heldout_events=events)


def cost_metrics(scene,d,idx,weights,boot):
    """Recompute RMSE and the weighting denominator on each scene draw."""
    ix=idx & (weights>0)
    w=weights[ix]
    s=scene.codes(d['scenario_id'][ix])
    real=d['G_c'][ix]
    current=(d['event'][ix]!=0).astype(float)
    values=[w]
    names=[]
    for key,tgt in [('head',current),('q1',real),('q2',real)]:
        pred=d['cost_'+key][ix].astype(float)
        e=pred-tgt
        for k,val in zip(('prediction','actual','bias','mae','rmse'),(pred,tgt,e,abs(e),e**2)):
            names.append(key+'_'+k)
            values.append(val*w)
    count,*vec=scene.aggregate(s,values,boot=boot)
    x=dict(zip(names,ratio(np.stack(vec),count)))
    for k in names:
        if k.endswith('rmse'):
            x[k]=np.sqrt(x[k])
    for k in ['prediction','bias','mae','rmse']:
        x['q2_minus_q1_'+k]=x['q2_'+k]-x['q1_'+k]
    return x


def weighted_windows(tick):
    """Replay-style H=3 sampling. Each eligible vehicle and then legal start is uniform."""
    starts=np.flatnonzero(tick==0)
    spans=np.diff(np.r_[starts,tick.size])
    n=np.repeat(spans,spans)
    # W=L-2 possible starts in 0..W-1, a state j is covered by starts j-3..j.
    width=n-2
    cover=np.maximum(0,np.minimum(width,tick+1)-np.maximum(0,tick-3))
    return cover/width.clip(1)


def train_telemetry(g,rows):
    src=(V7/'D' if g=='D0' else ROOT/g)/'logs/training.jsonl'
    with src.open() as f:
        for line in f:
            item=json.loads(line)
            met=item['metrics']
            rows.append(dict(group=g,step=int(item['gradient_updates']),
                             c_emp=(item.get('empirical') or {}).get('c_emp') if
                             (item['gradient_updates']==16 or not item['gradient_updates']%50000) else None,
                             budget_at_100k=met.get('empirical_cost'),
                             **{name:met.get(name) for name in ('d_k','I','cost_batch','ema_cost','beta',
                                                              'lambda_eff','lambda_pid','e','predicted_cost','actual_cost')}))


def t2(scene,groups):
    shared=arrays(cache('D0',275000)/'first_life.npz')
    reports,all_samples,logs=[],{},[]
    for g in groups:
        train_telemetry(g,logs)
        for step in ((200000,250000,275000,300000) if g=='D0' else (300000,)):
            print('T2',g,step,flush=True)
            refs=arrays(shared_path(g,step))
            assert all(np.array_equal(refs[k],shared[k]) for k in (*KEY,'tick'))
            for route,d in [('own',arrays(cache(g,step)/'first_life.npz')),('D275',shared|refs)]:
                real=d['G_c']
                event=d['event']!=0
                through=np.r_[d['tick'][1:]!=0,False]
                assert np.allclose(real,event+.997*np.r_[real[1:],0.]*through,rtol=0,atol=1e-8)
                sample_weight=weighted_windows(d['tick'])
                strata={'all':np.ones(len(real),bool),'initial':d['tick']==0,
                        'long':d['start_goal_distance']>=100,'H3_weighted':sample_weight>0,
                        'clean':d['clean_before'],'post':~d['clean_before'],
                        'instant_0':~event,'instant_1':event,'Gc=0':real==0,'0<Gc<1':(real>0)&(real<1),
                        '1≤Gc<3':(real>=1)&(real<3),'3≤Gc<10':(real>=3)&(real<10),'Gc≥10':real>=10}
                strata.update({f'before_{n}':d['pre_incident_steps']==n for n in (1,5,10,20)})
                for name,ix in strata.items():
                    row=dict(group=g,step=step,reference=route,subset=name,n=int(ix.sum()),
                             scenes=len(np.unique(d['scenario_id'][ix])))
                    boot=name in ('all','initial','long','H3_weighted','before_1','before_5','before_10','before_20')
                    weights=sample_weight if name=='H3_weighted' else np.ones_like(real)
                    x=cost_metrics(scene,d,ix,weights,boot)
                    if boot:
                        ci(row,x)
                        if name in ('all','initial','long','H3_weighted') and step in STEPS:
                            all_samples[g,step,route,name]=x
                    else:
                        row.update({k:v[0] for k,v in x.items()})
                    reports.append(row)
    return dict(cost_calibration=reports,paired_cost=compare(all_samples,groups),training_pid=logs)


def t3(scene):
    """Matched deployment streams. Keep all random repeats together within each scene."""
    rows,delta,raw=[],[],[]
    samples={}
    fields=['safe_success','success','collision','offroad','timeout','dnf','average_speed','route_completion',
            'long_stationary','timeout_never_3m','timeout_2_3m','end_goal_distance','task_return',
            'process_return','ddr_v4_return','episode_cost','progress_mps']
    for k in STEPS:
        for variant in VARIANTS:
            repeats=[]
            for repeat in ((1,2,3) if variant in RANDOM else (0,)):
                path=folder('D0',k,variant=variant,repeat=repeat)
                if not (path/'default_actor.json').exists():
                    raise FileNotFoundError(path)
                data=driving(path)
                scene.verify(data)
                dt=json.loads((path/'default_actor.json').read_text())['dt']
                data['progress_mps']=(data.start_goal_distance-data.end_goal_distance)/(dt*data.episode_length)
                data['timeout_never_3m']=data.timeout & ~data.entered_3m
                repeats.append(data)
                for band,ix in bands(data.start_goal_distance.to_numpy()).items():
                    raw.append(dict(step=k,variant=variant,repeat=repeat,band=band,n=int(ix.sum()),
                                    **data[ix][fields].mean().to_dict()))
            all_rows=pd.concat(repeats)
            for band,ix in bands(all_rows.start_goal_distance.to_numpy()).items():
                sel=all_rows[ix]
                n=len(sel)//len(repeats)
                sampled=scene.averages(sel.index.get_level_values(0),
                                      {key:sel[key] for key in (*fields,'collision_events','offroad_events','distance_m')})
                km=sampled.pop('distance_m')/1000
                for key in ('collision','offroad'):
                    sampled[key+'_per_km']=ratio(sampled.pop(key+'_events'),km)
                rows.append(ci(dict(step=k,variant=variant,band=band,n_vehicles=n,n_repeats=len(repeats)),sampled))
                samples[variant,k,band]=sampled
    for band in bands(np.zeros(1)):
        for v in VARIANTS:
            for k in (200000,275000):
                change=difference(samples[v,300000,band],samples[v,k,band])
                delta.append(ci(dict(band=band,kind='time',left=v,right=v,left_step=300000,right_step=k),change))
                if v!='default_actor':
                    base=difference(samples['default_actor',300000,band],samples['default_actor',k,band])
                    delta.append(ci(dict(band=band,kind='change_difference',left=v,right='default_actor',
                                         left_step=300000,right_step=k),difference(change,base)))
            if v!='default_actor':
                for k in STEPS:
                    delta.append(ci(dict(band=band,kind='matched',left=v,right='default_actor',left_step=k,right_step=k),
                                    difference(samples[v,k,band],samples['default_actor',k,band])))
    return dict(deployment=rows,paired_deployment=delta,individual_repeats=raw)


def write(tables):
    OUT.mkdir(parents=True,exist_ok=True)
    data={}
    for name,rows in tables.items():
        frame=pd.DataFrame(rows)
        path=OUT/(name+'.csv')
        tmp=path.with_suffix('.partial')
        frame.to_csv(tmp,index=False)
        tmp.replace(path)
        data[name]=frame
    return data


def main(history):
    groups=['D0'] if history else list(SPEC['fixed_start'])
    scene=Scenes(driving(folder('D0',200000)))
    tables={**t1(scene,groups),**t2(scene,groups),**t3(scene),**heldout(groups)}
    data=write(tables)
    from report_t123 import publish
    publish(data,history)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--history',action='store_true')
    main(cli.parse_args().history)
