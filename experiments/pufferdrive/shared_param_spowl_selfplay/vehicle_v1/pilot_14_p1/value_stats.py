"""P1 matched tape diagnostics. Map means are primary. n counts pairs, maps counts clusters."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent/'out'
BOOT = 3000
KEY = ['map_id','scenario_id','track_id','t','h']


@lru_cache(maxsize=8)
def draws(n):
    return np.random.default_rng(14103).multinomial(n,np.full(n,1/n),size=BOOT).astype(float)


def summarize(rows,labels,ids,metrics):
    # One weight per map in an estimand, even if some maps have more
    # outcome flips, pre-empted actions or valid queries than others.
    maps, rev = np.unique(ids,return_inverse=True)
    val = np.stack([np.where(mask,test,np.nan) for test,mask in metrics.values()],axis=1)
    total = np.zeros((len(maps),val.shape[1]))
    n = np.zeros_like(total)
    np.add.at(total,rev,np.nan_to_num(val))
    np.add.at(n,rev,np.isfinite(val))
    seen = n>0
    per = total/n.clip(min=1)
    w = draws(len(maps))
    denom = w @ seen
    boot = w @ per
    boot[denom==0] = np.nan
    boot /= denom.clip(min=1)
    for j,(name,(test,_)) in enumerate(metrics.items()):
        binary = np.asarray(test).dtype==np.bool_
        m = seen[:,j]
        z = boot[:,j]
        use = np.isfinite(z)
        lo,hi = np.quantile(z[use],[.025,.975]) if m.sum()>1 else (np.nan,np.nan)
        rows.append(dict(**labels,metric=name,n=int(n[:,j].sum()),maps=int(m.sum()),
                         count=int(total[:,j].sum()) if binary else None,
                         hit_maps=int((total[:,j]>0).sum()) if binary else None,
                         rate=total[:,j].sum()/n[:,j].sum() if m.any() else np.nan,
                         mean=per[m,j].mean() if m.any() else np.nan,
                         lo=lo,hi=hi,draws=use.sum()))


def measures(a, full_table):
    old,y = a.b_y,a.y
    success = y.eq(0).astype(int)-old.eq(0).astype(int)
    accident = y.isin([1,2]).astype(int)-old.isin([1,2]).astype(int)
    timeout = y.eq(3).astype(int)-old.eq(3).astype(int)
    change = a.changed.eq(1)
    flip = success!=0
    u = a.view_tick
    alive = (a.end>u) & (a.b_end>u)
    common = (a.end>u+3) & (a.b_end>u+3)
    delta = lambda k: a[k]-a['b_'+k]
    ret = delta('R')
    out = dict(changed=(change,True),unchanged=(~change,True),first=(a['first'].eq(1),True),
               same_y=(old==y,change),flip=(flip,change),acc_flip=(accident!=0,change),
               rescued=(success>0,True),lost=(success<0,True),net=(success,True),net_acc=(accident,True),
               safe=(y==0,True),collision=(y==1,True),offroad=(y==2,True),timeout=(y==3,True),
               return_delta=(ret,True),cut_delta=(delta('Rcut'),True),
               alive=(alive,True),common=(common,True),excluded=(~common,True),
               matched_changed=(common & change,True),matched_flip=(flip & common,change),
               flip_excluded=(flip & ~common,change),net_common=(success,common),
               net_acc_common=(accident,common),R_conflict=(ret*success<0,change & flip & ret.ne(0)))

    def rank(name,pred,truth,mask):
        eligible = change & mask & pred.notna() & truth.notna()
        valid = eligible & truth.ne(0)
        out['rank_'+name] = (pred*truth>0,valid)
        out['tie_'+name] = (pred.eq(0),valid)
        if full_table:
            out['same_'+name] = (truth.eq(0),eligible)
            out['gap_'+name] = (np.sign(truth)*pred,valid)

    h = a.h.iloc[0]
    if h==1:
        rank('q0',delta('q0'),ret,True)
        rank('s_q0',a.s_q0,ret,True)
    if h<=3:
        for k,tr in [('u',success),('d',ret),('g',success),('p',accident),('o',timeout)]:
            score, slope = delta('plan_'+k), a['s_plan_'+k]
            rank('plan_'+k,score,tr,True)
            rank('s_plan_'+k,slope,tr,True)
            rank('plan_live_'+k,score,tr,common)
            rank('plan_early_'+k,score,tr,~common)
            if full_table:
                diff = (delta('pi_'+k)*tr>0).astype(int)-(score*tr>0).astype(int)
                out['pi_minus_plan_'+k] = (diff,change & common & tr.ne(0))
        rank('plan_p_safe',-delta('plan_p'),success,True)
        rank('s_plan_model',a.s_plan_u,delta('plan_u'),True)
        for name,sel in [('rescue',success>0),('loss',success<0)]:
            rank('plan_'+name,delta('plan_u'),success,sel)
            rank('plan_live_'+name,delta('plan_u'),success,sel & common)
        for name,code in [('col',1),('off',2),('time',3)]:
            out['early_loss_'+name] = (y.eq(code),~common & (success<0))
        rank('s_u',a.s_u,success,True)
        rank('s_g',a.s_g,success,True)
        rank('s_p',a.s_p,accident,True)
        rank('s_d',a.s_d,ret,True)
        rank('s_model',a.s_u,delta('free_u'),True)
        rank('free_u',delta('free_u'),success,True)
        rank('free_g',delta('free_g'),success,True)
        rank('free_p',delta('free_p'),accident,True)
        rank('free_p_safe',-delta('free_p'),success,True)
        rank('free_d',delta('free_d'),ret,True)
    for tag in ['pi','wm','real','obs']:
        for k,tr in [('u',success),('g',success),('p',accident),('o',timeout),('d',ret)]:
            name = tag+'_'+k
            rank(name,delta(name),tr,common)
        rank(tag+'_p_safe',-delta(tag+'_p'),success,common)
    if not full_table:
        return out
    for tag in ['wm','real']:
        # Physical process Q remains defined after an accident. It is not
        # scored as an arrival predictor at post-accident states.
        rank(tag+'_q3',delta(tag+'_q3'),delta('R3'),True)
        rank(tag+'_g3',delta(tag+'_g3'),success,common)
        rank(tag+'_p3',delta(tag+'_p3'),accident,common)
        rank(tag+'_o3',delta(tag+'_o3'),timeout,common)
        rank(tag+'_p3_safe',-delta(tag+'_p3'),success,common)
    # A paired replacement gain counts changes in both directions. Ties
    # receive no credit but are separately tabulated by rank().
    for tag,ref in [('wm','pi'),('real','wm'),('obs','real')]:
        for k,tr in [('g',success),('u',success),('p',accident),('d',ret)]:
            diff = (delta(tag+'_'+k)*tr>0).astype(int)-(delta(ref+'_'+k)*tr>0).astype(int)
            m = change & common & tr.ne(0)
            name = tag+'_minus_'+ref+'_'+k
            out[name] = (diff,m)
            out['fixed_'+name] = (diff>0,m)
            out['broken_'+name] = (diff<0,m)
            out['both_wrong_'+name] = ((delta(tag+'_'+k)*tr<0) & (delta(ref+'_'+k)*tr<0),m)
    for j in range(3):
        out['z_mse'+str(j+1)] = (a['zerr'+str(j+1)],True)
        for tag in ['rhat','renc']:
            out[tag+'_mae'+str(j)] = ((a[tag+str(j)]-a['r'+str(j)]).abs(),True)
    # The following describe candidate-level levels, not just changed outcomes.
    for side in ['', 'b_']:
        outcomes = a[side+'y']
        for k in ['q0','wm_q3','real_q3']:
            truth = a[side+('R' if k=='q0' else 'R3')]
            err = a[side+k]-truth
            out[side+k+'_bias'] = (err,True)
            out[side+k+'_mae'] = (err.abs(),True)
        for tag in (['plan','free'] if h<=3 else [])+['pi','wm','real','obs']:
            ok = True if tag in ['free','plan'] else common
            d = a[side+tag+'_d']-a[side+'R']
            out[side+tag+'_bias'] = (d,ok)
            out[side+tag+'_mae'] = (d.abs(),ok)
            for k,tr in [('g',outcomes.eq(0)),('p',outcomes.isin([1,2])),('o',outcomes.eq(3))]:
                err = a[side+tag+'_'+k]-tr.astype(float)
                out[side+tag+'_'+k+'_bias'] = (err,ok)
                out[side+tag+'_'+k+'_brier'] = (err**2,ok)
    for k in ('g','p','o','u','d','q3','g3','p3'):
        out['state_gap_'+k] = ((a['real_'+k]-a['wm_'+k]).abs(),common)
    return out


def per_model(model,rows):
    files = sorted((OUT/'value').glob(model+'_*.csv'))
    if not files:
        return
    a = pd.concat([pd.read_csv(f,dtype={'scenario_id':str,'source':str}) for f in files],ignore_index=True)
    a = a.rename(columns={'view':'view_tick'})
    assert not a.duplicated(KEY+['arm']).any() and a.model.eq(model).all()
    assert a.groupby('map_id')[['scenario_id','track_id','group','b_y','b_end']].nunique().max().max()==1
    assert a.loc[a.changed==0,'b_y'].eq(a.loc[a.changed==0,'y']).all()
    assert a.loc[a.h>3,'s_u'].isna().all()
    assert a.plan_u.notna().eq(a.h<=3).all() and a.b_plan_u.notna().eq(a.h<=3).all()
    common = (a.end>a.view_tick+3)&(a.b_end>a.view_tick+3)
    assert (a.real_u.notna()&a.b_real_u.notna()).eq(common).all()
    # The handoff control contrast uses identical initial states. Its slope
    # cannot be borrowed from the original Actor baseline.
    g = a[a.arm=='G'].set_index(KEY).sort_index()
    mean = a[a.arm=='Gmean'].set_index(KEY).sort_index()
    assert g.index.equals(mean.index)
    if len(g):
        g = g.copy()
        for k in g.columns:
            if k.startswith('b_'):
                g[k] = mean[k[2:]]
            elif k.startswith('s_'):
                g[k] = np.nan
        # A real action comparison requires the exact G and Gmean tapes.
        tapes = {}
        for f in files:
            with np.load(f.with_suffix('.npz')) as z:
                tapes.update(zip(z['idx'],z['a']))
        diff = np.stack([tapes[i]-tapes[j] for i,j in zip(g.idx,mean.idx)])
        duration = np.minimum(np.minimum(g.end,mean.end),g.index.get_level_values('h'))
        g['changed'] = np.any((diff!=0) & (np.arange(90)<np.asarray(duration)[:,None])[:,:,None],(1,2)).astype(int)
        g['first'] = np.any(diff[:,0]!=0,1).astype(int)
        g['arm'] = 'G-Gmean'
        a = pd.concat([a,g.reset_index()],ignore_index=True)
    print(model,'maps',a.map_id.nunique(),'direct pairs',len(a)-len(g),'G vs mean',len(g),flush=True)

    def report(d,scope,time,parts=True,full=True):
        for part in (['all','turn','long','small'] if parts else ['all']):
            b = d[d.group.eq(part)] if part!='all' else d
            if len(b):
                labels = dict(model=model,h=b.h.iloc[0],scope=scope,time=time,group=part)
                summarize(rows,labels,b.map_id,measures(b,full))

    for h,b in a.groupby('h'):
        for label in ['G','Gmean','G-Gmean']:
            report(b[b.arm==label],label,0,parts=False)
        own = b[~b.arm.str.startswith('G')]
        start = own[own.t==0]
        report(start,'own',0)
        if h<=3:
            reverse = start.arm.str.endswith('-100')
            report(start[reverse],'reverse',0,full=False)
            report(start[~reverse],'nonreverse',0,full=False)
        if h==3:
            report(start[start.arm.isin(['B','C','D'])],'hold',0)
            report(own[own.t>0],'hold','later')
            for tick,d in own[own.t>0].groupby('t'):
                report(d,'hold',tick,full=False)
        for arm,part in start.groupby('arm'):
            report(part,arm,0,parts=False,full=False)
            report(part[part.group.eq('turn')],arm+'_turn',0,parts=False,full=False)


if __name__=='__main__':
    results = []
    for model in ['D300','C275','C300']:
        per_model(model,results)
    table = pd.DataFrame(results)
    table.to_csv(OUT/'value_stats.csv',index=False)
    main = table[table.scope.isin(['own','G','Gmean','G-Gmean','hold','reverse','nonreverse']) &
                 table.group.isin(['all','turn']) & table.time.isin([0,'later'])]
    keys = ['changed','flip','alive','common','matched_flip','rank_q0','rank_free_u',
            'rank_plan_u','rank_plan_g','rank_plan_d','rank_plan_p','rank_plan_p_safe',
            'rank_plan_loss','rank_plan_rescue','rank_plan_live_loss','rank_plan_live_rescue',
            'rank_plan_live_u','rank_plan_early_u','rank_s_plan_u','rank_s_plan_model',
            'rank_s_u','rank_s_model','rank_pi_g','rank_wm_g','rank_real_g','rank_obs_g',
            'rank_pi_u','rank_wm_u','rank_real_u','rank_obs_u','rank_wm_p','rank_real_p',
            'rank_wm_p_safe','rank_real_p_safe','real_minus_wm_g','real_minus_wm_u']
    main[main.metric.isin(keys)].to_csv(OUT/'value_key.csv',index=False)
