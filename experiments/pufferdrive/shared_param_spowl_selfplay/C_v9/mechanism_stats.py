"""Vehicle-preserving, scenario-paired fixed-panel safety analysis."""
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from mechanisms import OUT, ROOT, STORE, SPEC, strata, output

PROTO = json.loads((ROOT/'configs/driving_analysis.json').read_text())
NB = SPEC['ece_bins']
MAIN = {'all','initial','clean','post','short_mid','long','tail','interaction','positive'}
PROB_BOOT = {'all','initial','clean'}
BINS_Q = np.array([-np.inf,0.,.05,.1,.25,.5,1.,2.,5.,10.,20.,40.,80.,np.inf])


def ratio(x,y):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.divide(x,np.where(np.asarray(y)!=0,y,np.nan))


def ci(v):
    finite = v[1:][np.isfinite(v[1:])]
    if finite.size:
        lo,hi = np.quantile(finite,[.025,.975])
    else:
        lo=hi=np.nan
    return dict(value=v[0],lo=lo,hi=hi,draws=len(finite))


def pair_results(meta, sums, rows):
    def compare(a,b,name):
        for col in sorted(a.keys() & b.keys()):
            rows.append(dict(**meta,contrast=name,metric=col,**ci(a[col]-b[col])))
    for name in PROTO['pairs']+['D-A','B-C']:
        x,y=name.split('-')
        if x in sums and y in sums:
            compare(sums[x],sums[y],name)
    if set('ABCD') <= sums.keys():
        for name,weights in PROTO['effects'].items():
            for col in sorted(set.intersection(*(set(sums[g]) for g in 'ABCD'))):
                d=sum(w*sums[g][col] for w,g in zip(weights,'ABCD'))
                rows.append(dict(**meta,contrast=name,metric=col,**ci(d)))
    if meta['subset'] not in {'clean','initial'}:
        return  # task P is never defined on post-incident frames
    for g in 'ABCD':
        if g not in sums:
            continue
        s=sums[g]
        for k in ('brier','ece','auprc','auc'):
            if 'taskP_'+k in s and 'P_'+k in s:
                rows.append(dict(**meta,contrast=f'{g} safety-task',metric=k,**ci(s['P_'+k]-s['taskP_'+k])))


def ranking(pred,truth):
    """Average precision (step integral) and AUROC with half credit for ties."""
    truth=truth.astype(bool)
    if not truth.any() or truth.all():
        return np.nan,np.nan
    # Count all scores >= each distinct positive threshold.
    pos,neg=np.sort(pred[truth]),np.sort(pred[~truth])
    cut,mass=np.unique(pos,return_counts=True)
    tp=len(pos)-np.searchsorted(pos,cut)
    lt=np.searchsorted(neg,cut)
    le=np.searchsorted(neg,cut,side='right')
    return np.average(tp/(tp+len(neg)-lt),weights=mass), np.average((lt+le)/(2*len(neg)),weights=mass)


def ranking_draws(p,y,idx,w):
    """Same tied-score metrics without resampling individual frames.

    For a given score cut, the number of observations in each original scene
    above that cut changes linearly with scene multiplicity. Store these
    counts only at distinct positive cuts. Cumulative weights below the lowest
    positive threshold contribute to AUROC via each draw's total negatives.
    """
    y=y.astype(bool)
    cuts=np.unique(p[y])[::-1]
    if not len(cuts) or y.all():
        return np.full(len(w),np.nan),np.full(len(w),np.nan)
    cut=np.searchsorted(-cuts,-p)
    def counts(valid):
        return np.bincount(idx[valid]*(len(cuts)+1)+cut[valid],
                           minlength=w.shape[1]*(len(cuts)+1)).reshape(w.shape[1],-1)
    positives=counts(y)[:,:-1]
    neg=counts(~y)
    ties=counts((~y)&np.isin(p,cuts))[:,:-1]
    neg_ge=np.cumsum(neg[:,:-1],axis=1)
    if np.count_nonzero(ties):
        neg_gt_mid=neg_ge-.5*ties
    else:
        neg_gt_mid=None
    # Zero columns and rows do not need a multiplication.
    keep=positives.sum(1)>0
    P=positives[keep].astype(np.float32)
    N=neg_ge.astype(np.float32)
    if neg_gt_mid is not None:
        neg_gt_mid=neg_gt_mid.astype(np.float32)
    nneg=w@neg.sum(1)
    auc=np.full(len(w),np.nan)
    ap=auc.copy()
    for i in range(0,len(w),512):
        sl=slice(i,i+512)
        weight=w[sl].astype(np.float32)
        pm=weight[:,keep]@P
        tp=pm.cumsum(1)
        fp=weight@N
        with np.errstate(divide='ignore',invalid='ignore'):
            ap[sl]=ratio((tp*pm/np.maximum(1.,tp+fp)).sum(1,dtype='f8'),tp[:,-1])
            greater=weight@neg_gt_mid if neg_gt_mid is not None else fp
            auc[sl]=1-ratio((pm*greater).sum(1,dtype='f8'),tp[:,-1]*nneg[sl])
        ap[sl][nneg[sl]==0]=np.nan
    np.testing.assert_allclose([ap[0],auc[0]],ranking(p,y),atol=2.e-7)
    return ap,auc


def score_columns(d):
    y=d['G_c']
    pred=d['Q'].astype('f8')
    td=d['Y_train'].astype('f8')
    pos=y>0
    cols=dict(actual=y, prediction=pred, bias=pred-y,mae=np.abs(pred-y),rmse=(pred-y)**2,
              td=td,td_gap=td-y,fit_gap=pred-td,td_mae=np.abs(td-y),fit_mae=np.abs(pred-td),
              td_observed_action=d['Y_obs'],td_mean_action=d['Y_pi'],
              td_action_gap=td-d['Y_obs'],td_action_sd=d['Y_sd'],
              incidence=pos.astype('f8'))
    if 'Q_alt' in d:
        alt=d['Q_alt'].astype('f8')
        cols.update(alt=alt,alt_shift=alt-pred,alt_bias=alt-y,alt_mae=abs(alt-y))
    if 'M' in d:
        for f in ['M','M_mix']:
            x=d[f].astype('f8')
            err=x-y
            for k,q in zip(('mean','bias','mae','rmse'),(x,err,abs(err),err**2)):
                cols[f+'_'+k]=np.where(pos,q,np.nan)
        cols['M_actual']=np.where(pos,y,np.nan)
    if 'Y_p' in d:
        cols['td_probability']=d['Y_p']
    for h in (1,2,3):
        q=d[f'Q_hat{h}'].astype('f8')
        cols[f'Q{h}']=q
        cols[f'delta_Q{h}']=q-pred
        cols[f'delta_mae{h}']=abs(q-y)-cols['mae']
        cols[f'Q{h}_mae']=abs(q-y)
        cols[f'Q{h}_input_drift']=abs(q-pred)
        cols[f'Q{h}_fit_mae']=abs(q-td)
        cols[f'Q{h}_matched_mae']=np.where(np.isfinite(q),cols['mae'],np.nan)
        if 'P' in d:
            ph=d[f'P_hat{h}'].astype('f8')
            cols[f'delta_brier{h}']=(ph-pos)**2-(d['P']-pos)**2
    return cols


def gradients(d):
    arrays={k[5:]:v.astype(float) for k,v in d.items() if k.startswith('grad_')}
    norm={key:np.linalg.norm(v,axis=1) for key,v in arrays.items()}
    out={k+'_norm':v for k,v in norm.items()}
    pairs=[('Q','task'),('P','task'),('P','Q'),('P','M'),('partP','partM'),
           ('partP','task'),('partM','task'),('active','task')]
    for a,b in pairs:
        if a not in arrays or b not in arrays:
            continue
        valid=(norm[a]>1e-10)&(norm[b]>1e-10)
        m=(arrays[a]*arrays[b]).sum(1)
        cos=ratio(m,np.where(valid,norm[a]*norm[b],0.)).clip(-1,1)
        out[a+'_'+b+'_cos']=cos
        out[a+'_'+b+'_conflict']=np.where(valid,cos<0,np.nan)
    if 'partP' in arrays:
        for key in ('partP','partM'):
            dot=(arrays[key]*arrays['Q']).sum(1)
            out[key+'_projection']=ratio(dot,np.where(norm['Q']>1e-7,norm['Q']**2,0.))
        err=arrays['Q']-arrays['partP']-arrays['partM']
        out['chain_residual']=np.linalg.norm(err,axis=1)
    return out


def agg(w,idx,cols):
    vals=[]
    for x in cols.values():
        valid=np.isfinite(x)
        vals.extend([np.bincount(idx[valid],weights=x[valid],minlength=w.shape[1]),
                     np.bincount(idx[valid],minlength=w.shape[1])])
    total=w@np.column_stack(vals)
    out=ratio(total[:,::2],total[:,1::2])
    return {k:(np.sqrt(out[:,j]) if k.endswith('rmse') else out[:,j]) for j,k in enumerate(cols)}


def probabilities(meta,k,p,y,idx,w,boot,rows):
    n=len(y)
    b=np.minimum((p*NB).astype(int),NB-1)
    est=agg(w,idx,{'pred':p,'actual':y,'brier':(p-y)**2,
                   **{f'gap{j}':(p-y)*(b==j) for j in range(NB)}})
    est['ece']=sum(abs(est.pop('gap'+str(j))) for j in range(NB))
    est['bias']=est['pred']-est['actual']
    ap,auc=ranking(p,y)
    if boot:
        est['auprc'],est['auc']=ranking_draws(p,y,idx,w)
    row=dict(**meta,source=k,n=n,positives=int(y.sum()),scenes=np.unique(idx).size,auprc=ap,auc=auc)
    row.update({q:v[0] for q,v in est.items()})
    rows['probability'].append(row)
    for j in range(NB):
        ix=b==j
        rows['probability_bins'].append(dict(**meta,source=k,lo=j/NB,hi=(j+1)/NB,
                n=int(ix.sum()),positives=int(y[ix].sum()),
                pred=p[ix].mean() if ix.any() else np.nan,actual=y[ix].mean() if ix.any() else np.nan))
    return est


def run_panel(g,step,panel,d,idx,weights,rows,store):
    estimates=score_columns(d)
    grad=gradients(d)
    y=d['G_c']
    vehicle=(d['tick']==0).cumsum()
    for key,mask in strata(d).items():
        if not mask.any():
            continue
        boot=(key in MAIN and step==300000) or (key in {'initial','all','clean'} and panel=='own')
        w=weights if boot else weights[:1]
        ix=idx[mask]
        meta=dict(model=g,step=step,panel=panel,subset=key)
        detail=dict(n=int(mask.sum()),vehicles=np.unique(vehicle[mask]).size,scenes=np.unique(ix).size,
                    n_pos=int((y[mask]>0).sum()))
        vals=agg(w,ix,{k:x[mask] for k,x in estimates.items()})
        vals['under']=1-ratio(vals['prediction'],vals['actual'])
        info={k:v[0] for k,v in vals.items()}
        info.update(net_bias_share=ratio(estimates['bias'][mask].sum(),estimates['bias'].sum()),
                    cost_share=ratio(y[mask].sum(),y.sum()),frame_share=mask.mean())
        for h in (1,2,3):
            info[f'Q{h}_n']=np.isfinite(estimates[f'Q{h}'][mask]).sum()
        rows['cost'].append(dict(**meta,**detail,**info))
        gv=agg(w,ix,{k:x[mask] for k,x in grad.items()})
        gv['weighted_to_task']=ratio(gv['weighted_norm'],gv['task_norm'])
        info={k:v[0] for k,v in gv.items()}
        info.update({k+'_n':int(np.isfinite(v[mask]).sum()) for k,v in grad.items() if k.endswith('_cos')})
        if 'chain_residual' in grad:
            info.update(max_chain_residual=grad['chain_residual'][mask].max())
        rows['action_gradient'].append(dict(**meta,**detail,**info))
        samplekeys=['actual','prediction','bias','mae','rmse','under','td','td_gap','fit_gap',
                    'delta_mae1','delta_mae3','M_mae','M_bias','M_rmse','alt_shift','alt_bias']
        chosen={k:vals[k] for k in samplekeys if k in vals}
        for k in ('P','taskP'):
            if k not in d:
                continue
            # Task classes become invalid after the first incident. A clean
            # comparison always has the identical mask for both predictors.
            use=mask & d['clean_before'] if k=='taskP' else mask
            if not use.any():
                continue
            rank_boot=boot and step==300000 and key in PROB_BOOT and (k=='P' or key!='all')
            z=probabilities(meta,k,d[k][use].astype('f8'),(y[use]>0).astype(float),
                             idx[use],w,rank_boot,rows)
            for col,val in z.items():
                chosen[k+'_'+col]=val
        for k in ('partP_partM_cos','partP_partM_conflict','active_task_cos',
                  'active_task_conflict','weighted_norm','Q_norm','P_norm','partP_norm','partM_norm'):
            if k in gv:
                chosen['gradient_'+k]=gv[k]
        if boot:
            for name,arr in chosen.items():
                rows['intervals'].append(dict(**meta,metric=name,**ci(arr)))
            if step==300000:
                # Retain values only, not the complete intermediate work arrays.
                store[panel,key][g]={k:v.copy() for k,v in chosen.items()}
        if key in ('all','clean','initial','short_mid','long','tail'):
            for lo,hi in zip(BINS_Q,BINS_Q[1:]):
                ix=mask & (d['Q']>=lo) & (d['Q']<hi)
                rows['cost_bins'].append(dict(**meta,lo=lo,hi=hi,n=ix.sum(),
                    actual=y[ix].mean() if ix.any() else np.nan,pred=d['Q'][ix].mean() if ix.any() else np.nan))
            if 'M' in d:
                pos=mask & (y>0)
                for name in ('G_c','M','M_mix'):
                    if pos.any():
                        values=d[name][pos]
                        q=np.quantile(values,[.05,.25,.5,.75,.95,.99])
                        rows['conditional_distribution'].append(dict(**meta,source=name,n=pos.sum(),
                              mean=values.mean(),p05=q[0],p25=q[1],median=q[2],p75=q[3],p95=q[4],p99=q[5]))
    if g=='R':
        # R is identical on the two references. Reuse without re-scoring.
        for key in MAIN:
            store['R',key]['R']=store['own',key]['R']


def online_gradients(groups='ABCD'):
    """Actual policy-gradient snapshots, not estimates made from the evaluation set."""
    records=[]
    for group in groups:
        with (ROOT/group/'logs/training.jsonl').open() as src:
            for line in src:
                row=json.loads(line)
                log_step=int(row['gradient_updates'])
                # 225K and 275K fall inside a vector batch. The log's counter
                # is the end of that batch, grad_diag describes the milestone.
                step={225008:225000,275008:275000}.get(log_step,log_step)
                diag=row.get('grad_diag')
                if not diag:
                    continue
                lam=row['metrics']['lambda_eff']
                record=dict(model=group,step=step,log_step=log_step,lambda_eff=lam,**diag)
                if group in ('B','D'):
                    gp,gm,gq=map(diag.get,('g_P','g_M','g_Q'))
                    if gq>1e-8:
                        # Signed shares of the projection onto the raw joint
                        # gradient, not fractions of the subsequent Adam delta.
                        cross=diag['cos_P_M']*gp*gm
                        record['projected_P']=(gp**2+cross)/gq**2
                        record['projected_M']=(gm**2+cross)/gq**2
                records.append(record)
    return pd.DataFrame(records).drop_duplicates(['model','step'],keep='last')


def summarize():
    tic=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    rows=defaultdict(list)
    dist=defaultdict(dict)
    with np.load(output('R',300000,'own'),allow_pickle=False) as z:
        common={k:z[k] for k in ('scenario_id','track_id','tick','action','G_c','start_goal_distance')}
    ids=np.unique(common['scenario_id'])
    n=len(ids)
    assert n==256
    boot=SPEC['bootstrap']
    weights=np.ones((boot['replicates']+1,n))
    weights[1:]=np.random.default_rng(boot['seed']).multinomial(n,np.full(n,1/n),size=boot['replicates'])
    actors=[]
    for g in SPEC['models']:
        for k in ([300000] if g=='R' else SPEC['steps']):
            actor=pd.read_csv(STORE/f'{g}_{k}_actor.csv')
            actors.append(actor.assign(model=g,step=k))
            for panel in (('own',) if g=='R' else ('own','R')):
                with np.load(output(g,k,panel),allow_pickle=False) as z:
                    d={key:z[key] for key in z.files}
                if panel=='R':
                    for key,x in common.items():
                        np.testing.assert_array_equal(d[key],x)
                ix=np.searchsorted(ids,d['scenario_id'])
                np.testing.assert_array_equal(ids[ix],d['scenario_id'])
                run_panel(g,k,panel,d,ix,weights,rows,dist)
                print('Safety stats',g,k,panel,f'{time.monotonic()-tic:.1f}s',flush=True)
    for (panel,key),samples in dist.items():
        pair_results(dict(panel=panel,subset=key),samples,rows['pairs'])
    tables={key:pd.DataFrame(values) for key,values in rows.items()}
    tables['actor_gradient']=pd.concat(actors,ignore_index=True)
    tables['online_gradients']=online_gradients()
    for name,table in tables.items():
        path=OUT/(name+'.csv')
        table.to_csv(path.with_suffix('.partial'),index=False,float_format='%.10g')
        path.with_suffix('.partial').replace(path)
    from mechanism_report import report
    report(tables)
    print('Mechanism analysis complete',round(time.monotonic()-tic,1),'s')
