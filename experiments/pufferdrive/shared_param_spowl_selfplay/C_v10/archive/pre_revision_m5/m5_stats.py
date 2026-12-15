"""Evaluate the held-out intervention branches. Resample intact scenarios, never pairs."""
import sys
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
STORE=ROOT/'artifacts/m5'
OUT=ROOT/'analysis/m5'
CFG=json.loads((ROOT/'configs/m5.json').read_text())
DRAW=CFG['bootstrap']['draws']
MODELS=('P0','P1','P2','T93')
CONTRASTS=(('P1','P0'),('P2','P1'),('P2','T93'))


def ratio(x,y):
    return np.divide(x,y,out=np.full(np.broadcast(x,y).shape,np.nan),where=y!=0)


def estimate(values):
    use=values[1:][np.isfinite(values[1:])]
    low,high=np.quantile(use,[.025,.975]) if len(use) else (np.nan,np.nan)
    return dict(value=values[0],lo=low,hi=high,valid_draws=len(use))


def by_scene(scene_id):
    ids,g=np.unique(scene_id,return_inverse=True)
    counts=np.ones((1+DRAW,len(ids)),np.float32)
    rng=np.random.default_rng(CFG['bootstrap']['seed'])
    counts[1:]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=DRAW)
    return ids,g,counts


def average_precision(scores,y,w,ix,boot):
    # Tie-aware AP at distinct positive thresholds. Collapse each label's mass by scene.
    pos=np.unique(scores[y==1])
    if not len(pos): return np.full(len(boot),np.nan)
    k=np.searchsorted(pos,scores,side='right')
    shape=len(pos)+1,boot.shape[1]
    def above(weight):
        m=np.bincount(k*shape[1]+ix,weights=weight,minlength=shape[0]*shape[1]).reshape(shape)[1:][::-1]
        return np.cumsum(m,axis=0).astype(np.float32)
    true,all_=above(y*w),above(w)
    values=[]
    for start in range(0,len(boot),1024):
        b=boot[start:start+1024]
        hits,counts=b@true.T,b@all_.T
        delta=np.diff(hits,axis=1,prepend=np.zeros((len(b),1),np.float32))
        pr=np.divide(hits,counts,out=np.zeros_like(hits),where=counts>0)
        values.append(ratio((pr*delta).sum(1,dtype=np.float64),hits[:,-1]))
    return np.concatenate(values)


def summarize(pool,rows,ix,data):
    frame=rows.loc[ix]
    ids,gi,boot=by_scene(frame.scenario_id.to_numpy())
    keep=data['valid'][ix]
    y=data['incident'][ix]
    good=data['safe'][ix]
    late=data['clean_timeout'][ix]
    cost=data['cost'][ix]
    route=data['route'][ix]
    radius=data['radius'][ix]
    n=len(ix)
    w=keep/keep.sum(1,keepdims=True)
    i,j=np.triu_indices(keep.shape[1],1)
    valid=keep[:,i]&keep[:,j]
    delta=y[:,i]-y[:,j]
    diff=valid & (delta!=0)
    effective=diff.any(1)
    den=np.bincount(gi,minlength=len(ids))
    count=boot@den
    pair_den=boot@np.bincount(gi,weights=diff.sum(1))
    meta=dict(pool=pool,scenes=len(ids),n=n,actions=keep.sum(),base_incidents=int(y[:,0].sum()),
              possible_prevent=int(((y[:,0]==1)&effective).sum()),possible_added=int(((y[:,0]==0)&effective).sum()),
              distinguishable=effective.sum(),coverage=effective.mean(),ties=1-diff.sum()/valid.sum(),
              valid_pairs=valid.sum(),non_tied_pairs=diff.sum(),all_tied=(~effective).sum())
    print(meta,flush=True)
    scored,cal,bootstrap,per_scene=[],[],{},[]
    def sums(x):
        return np.bincount(gi,weights=x,minlength=len(ids))
    for model in MODELS:
        p=data['pred'][model]['P'][ix].astype(float)
        pred_delta=p[:,i]-p[:,j]
        pair_mse=(((pred_delta-delta)**2*valid).sum(1)/valid.sum(1))
        pair_hits=(diff*(np.sign(pred_delta*delta)+1)*.5).sum(1)
        rank_eff=ratio(pair_hits,diff.sum(1))
        selected=np.where(keep,p,np.inf).argmin(1)
        fix=(np.arange(n),selected)
        random=(np.arange(keep.shape[1])[None,:]>=5)&keep
        eq=random&(abs(radius-radius[fix][:,None])<=2e-7)&(radius[fix][:,None]>0)
        eq[radius[fix]==0,0]=True
        if not eq.any(1).all(): raise ValueError('Missing matched random action')
        def match(x): return (x*eq).sum(1)/eq.sum(1)
        cuts=np.minimum((p*10).astype(int),9)
        bias=np.array([sums((w*(cuts==b)*(p-y)).sum(1)) for b in range(10)])
        for b in range(10):
            bi=keep&(cuts==b)
            ww=w*bi
            true=(ww*y).sum()
            cal.append(dict(pool=pool,model=model,bin=b,actions=bi.sum(),snapshot_mass=ww.sum(),
                           observed=true/ww.sum() if ww.sum() else np.nan,
                           predicted=(ww*p).sum()/ww.sum() if ww.sum() else np.nan))
        metrics=dict(brier=(w*(p-y)**2).sum(1),true_risk=(w*y).sum(1),pred_p=(w*p).sum(1),pair_mse=pair_mse,
            selected_incident=y[fix],avoided=y[:,0]*(1-y[fix]),added=(1-y[:,0])*y[fix],
            drop_incident=y[:,0]-y[fix],safe_net=good[fix]-good[:,0],extra_timeout=late[fix]-late[:,0],
            cost_reduction=cost[:,0]-cost[fix],route_gain=route[fix]-route[:,0],nonzero=selected>0,
            matched_drop_incident=match(y)-y[fix],matched_safe_net=good[fix]-match(good),
            matched_cost_reduction=match(cost)-cost[fix],matched_extra_timeout=late[fix]-match(late),
            pair_hits=pair_hits,rank_equal_snapshot=np.nan_to_num(rank_eff))
        values=np.stack([sums(x) for x in metrics.values()],1)
        m={k:v for k,v in zip(metrics,(boot@values).T)}
        m['pair_rank']=ratio(m.pop('pair_hits'),pair_den)*count
        m['rank_equal_snapshot']=ratio(m['rank_equal_snapshot'],boot@sums(effective))*count
        m['ece']=np.abs(boot@bias.T).sum(1)
        m={k:v/count for k,v in m.items()}
        m['auprc']=average_precision(p[keep],y[keep],w[keep],np.broadcast_to(gi[:,None],keep.shape)[keep],boot)
        bootstrap[model]=m
        rec=dict(pool=pool,model=model)
        for k,v in m.items():
            rec[k]=v[0]
            if k in ('avoided','added','safe_net','extra_timeout','drop_incident'):
                rec['count_'+k]=round(v[0]*n)
        scored.append(rec)
        if pool in ('natural','conflict'):
            sub=frame.copy()
            for k,v in metrics.items(): sub[k]=v
            sub['model']=model
            sub['choice']=selected
            sub['chosen_radius']=radius[fix]
            sub['true_ties']=valid.sum(1)-diff.sum(1)
            sub['distinguishable_pairs']=diff.sum(1)
            per_scene.append(sub)
    intervals=[]
    for model,m in bootstrap.items():
        for k,draws in m.items():
            intervals.append(dict(pool=pool,kind='level',model=model,metric=k,**estimate(draws)))
    for a,b in CONTRASTS:
        for k,v in bootstrap[a].items():
            intervals.append(dict(pool=pool,kind='paired',model=f'{a}-{b}',metric=k,
                                  **estimate(v-bootstrap[b][k])))
    return meta,scored,intervals,cal,per_scene


def stratified(data,frame):
    # Candidate weights give each snapshot unit mass before applying each tail filter.
    valid=data['valid']
    w=valid/valid.sum(1,keepdims=True)
    y=data['incident']
    cost=data['cost']
    rows=[]
    distance=frame.start_goal_distance.to_numpy()
    masks={'all':distance>=0,'short_mid':distance<100,'long':distance>=100}
    levels=(0,25,50,100,150,200,np.inf)
    for lo,hi in zip(levels,levels[1:]): masks[f'{lo}-{hi}']=(distance>=lo)&(distance<hi)
    for cohort in ('natural','conflict'):
        flags=(frame.cohort==cohort).to_numpy()
        for band,b in masks.items():
            for tail,cond in [('all',valid),('G>=10',valid&(cost>=10))]:
                inside=cond&(flags&b)[:,None]
                n=inside.sum()
                for model in MODELS:
                    values=data['pred'][model]
                    summary=dict(pool=cohort,band=band,cost_slice=tail,model=model,actions=int(n),
                                 snapshots=int(inside.any(1).sum()),incident_actions=int((inside&y.astype(bool)).sum()))
                    for k,actual in [('P',y),('M',cost),('M_mix',cost),('Q',cost)]:
                        if k not in values: continue
                        hyp=values[k]
                        mask=inside&(cost>0) if k.startswith('M') else inside
                        if mask.any():
                            weights=w[mask]
                            mean=lambda x:np.average(x[mask],weights=weights)
                            summary.update({k+'_true':mean(actual),k+'_pred':mean(hyp),
                                k+'_bias':mean(hyp-actual),k+'_mae':mean(abs(hyp-actual)),
                                k+'_rmse':np.sqrt(mean((hyp-actual)**2))})
                    rows.append(summary)
    return pd.DataFrame(rows)


def run():
    start=perf_counter()
    data=torch.load(STORE/'heldout.pt',weights_only=False,map_location='cpu')
    frame=pd.DataFrame(data['rows'])
    fit_coverage=[]
    for group in ('natural','conflict'):
        count=effective=pairs=possible=0
        for path in sorted(STORE.glob('train_fork_*.pt')):
            block=torch.load(path,weights_only=False,map_location='cpu')
            for i,r in enumerate(block['rows']):
                if r['cohort']!=group: continue
                y=block['incident'][i,block['valid'][i]]
                n=y.size
                count+=1
                effective+=int(y.min()!=y.max())
                pairs+=int(y.sum()*(n-y.sum()))
                possible+=n*(n-1)//2
        fit_coverage.append(dict(pool=group,snapshots=count,distinguishable=effective,non_tied_pairs=pairs,
                                 all_pairs=possible,coverage=effective/count))
    pd.DataFrame(fit_coverage).to_csv(OUT/'training_coverage.csv',index=False)
    predictions={f'{m}_{k}':v for m,outputs in data['pred'].items() for k,v in outputs.items()}
    ii,jj=np.nonzero(data['valid'])
    records=frame.iloc[ii].copy()
    records['candidate']=np.array(['actor','long_plus','long_minus','steer_plus','steer_minus','random1','random2','random3','random4'])[jj]
    records['longitudinal'],records['steering']=data['action'][ii,jj].T
    for k in ('radius','cost','route','steps','frames','incident','collision','offroad','safe','clean_timeout','success'):
        records[k]=data[k][ii,jj]
    for k,v in predictions.items(): records[k]=v[ii,jj]
    records.to_csv(OUT/'candidates.csv',index=False)
    effective=(data['incident']*data['valid']).any(1)&((1-data['incident'])*data['valid']).any(1)
    pools={f:(frame.cohort==f).to_numpy() for f in ('natural','conflict')}
    pools.update({f+'_effective':m&effective for f,m in pools.items()})
    pools['effective']=effective
    meta,scored,intervals,cal,details=[],[],[],[],[]
    for key,m in pools.items():
        if not m.any(): continue
        summary,point,ci,bins,individual=summarize(key,frame,np.flatnonzero(m),data)
        meta.append(summary)
        scored+=point
        intervals+=ci
        cal+=bins
        details+=individual
    for key,rows in [('coverage',meta),('estimates',scored),('paired',intervals),('calibration',cal)]:
        pd.DataFrame(rows).to_csv(OUT/f'{key}.csv',index=False)
    pd.concat(details,ignore_index=True).to_csv(OUT/'selected.csv',index=False)
    stratified(data,frame).to_csv(OUT/'strata.csv',index=False)
    (OUT/'stats_seconds.txt').write_text(str(perf_counter()-start)+'\n')


if __name__=='__main__': run()
