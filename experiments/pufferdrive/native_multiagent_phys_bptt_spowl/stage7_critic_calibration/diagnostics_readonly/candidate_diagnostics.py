"""Recompute candidate ranking and paired scene bootstrap on stored predictions."""
from pathlib import Path
import json
import csv

import numpy as np
from local_statistics import ranks, kendall

OUT = Path(__file__).resolve().parent
STAGE = OUT.parent
N_REPS = 20_000
SEED = 20261204
KINDS = ('implicit','P0','P1')
LIMIT = json.loads((STAGE/'configs/critic_calibration_gate_a.json').read_text())['cost_limit']


def divide(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=b>0)


def mean_by_scene(n,ix,pred,true):
    metrics = ('spearman','kendall','top1_regret','top1_true_cost','safe_count','no_safe_in_bank')
    values = np.full((n,len(metrics)),np.nan)
    for i in range(n):
        x,y = pred[ix==i],true[ix==i]
        if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0:
            values[i,:2] = np.corrcoef(ranks(x),ranks(y))[0,1],kendall(x,y)
        chosen = y[x==x.min()].mean()
        count = int(np.sum(x<=LIMIT))
        values[i,2:] = (chosen-y.min(),chosen,count,count==0)
    return dict(zip(metrics,values.T))


def sample_mean(w,v):
    on = np.isfinite(v)
    return divide(np.sum(w[:,on]*v[None,on],axis=1),w[:,on].sum(1))


def pooled_curves(pred,danger,ix,w):
    order = np.argsort(-pred,kind='stable')
    group = np.r_[0,np.flatnonzero(np.diff(pred[order]))+1]
    d = danger[order]
    clusters = ix[order]
    stats, curves = [], []
    for block in np.array_split(w,max(1,len(w)//256)):
        count = np.add.reduceat(block[:,clusters],group,axis=1)
        pos = np.add.reduceat(block[:,clusters]*d[None],group,axis=1)
        neg = count-pos
        c_p = np.cumsum(pos,axis=1)
        c_n = np.cumsum(neg,axis=1)
        p,n = c_p[:,-1],c_n[:,-1]
        roc = divide(np.sum(pos*(n[:,None]-c_n+.5*neg),axis=1),p*n)
        ap = divide(np.nansum(pos*divide(c_p,c_p+c_n),axis=1),p)
        stats.append(np.column_stack((roc,ap)))
        curves.append((count,pos))
    return np.concatenate(stats),curves


def counterfactual_miss(curves,allow,draw_counts):
    values = []
    offset = 0
    for count,pos in curves:
        size = len(count)
        reject = draw_counts[offset:offset+size]-allow[offset:offset+size]
        at_most = np.cumsum(count,axis=1)
        fraction = np.zeros_like(count)
        np.divide(reject[:,None]-(at_most-count),count,out=fraction,where=count>0)
        fraction = np.clip(fraction,0,1)
        values.append(1-divide(np.sum(pos*fraction,axis=1),pos.sum(1)))
        offset += size
    assert offset==len(allow)
    return np.concatenate(values)


def calc(pred,true,ix,n,w):
    danger = true>LIMIT
    safe = pred<=LIMIT
    tot = np.stack([np.bincount(ix,weights=m,minlength=n) for m in
                    (danger&safe,safe,danger,np.ones(len(ix)),np.abs(pred-true))],1)
    miss,allow,bad,count,errors = (w@tot).T
    out = {
        'false_safe':divide(miss,allow),
        'dangerous_miss':divide(miss,bad),
        'coverage':divide(allow,count),
        'unsafe_fraction':1-divide(allow,count),
        'mae':divide(errors,count),
    }
    out.update({k:sample_mean(w,v) for k,v in mean_by_scene(n,ix,pred,true).items()})
    curve,cache = pooled_curves(pred,danger,ix,w)
    out.update(auroc=curve[:,0],auprc=curve[:,1])
    counts = dict(missed=int(miss[0]),safe=int(allow[0]),dangerous=int(bad[0]),candidates=int(count[0]),
                  no_safe_scenes=int(np.sum(np.bincount(ix,weights=safe,minlength=n)==0)))
    return out,counts,(allow,count,cache)


def ci(x):
    x = x[1:][np.isfinite(x[1:])]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else [None,None]


def point(x):
    return float(x[0]) if np.isfinite(x[0]) else None


def compare(a,b):
    out = {}
    for k in a:
        left,right = a[k],b[k]
        out[k] = dict(pre=point(left),pre_ci=ci(left),post=point(right),post_ci=ci(right),
                      delta=point(right-left),delta_ci=ci(right-left))
    return out


def scene_weights(n):
    rng = np.random.default_rng(SEED)
    choices = rng.integers(n,size=(N_REPS,n))
    counts = np.zeros((N_REPS+1,n),dtype='float64')
    counts[0] = 1
    np.add.at(counts,(np.arange(1,N_REPS+1)[:,None],choices),1)
    return counts


def unpack(rows,version,kind,scope):
    field = 'sequence' if scope=='sequence' else 'endpoint'
    v = lambda row: row['scores'][version][kind]
    return np.asarray([v(x)[field][1] for x in rows])


def analyse(rows,kind,h,scope):
    ids,ix = np.unique([r['scenario_id'] for r in rows],return_inverse=True)
    true = np.asarray([r['common_value'][1] for r in rows])
    if scope=='terminal':
        true = (true-np.asarray([r['prefix_contribution'][1] for r in rows])) / .997**h
    gen = {v:unpack(rows,v,kind,scope) for v in ('pre','post')}
    n = len(ids)
    w = scene_weights(n)
    pre,c0,(coverage0,total,c0curve) = calc(gen['pre'],true,ix,n,w)
    post,c1,(coverage1,_,c1curve) = calc(gen['post'],true,ix,n,w)
    if scope=='terminal':
        for tag,scores in [('pre',pre),('post',post)]:
            actual = np.asarray([r['scores'][tag][kind]['real_endpoint'][1] for r in rows])
            sums = w@np.bincount(ix,weights=np.abs(actual-true),minlength=n)
            scores['true_state_mae'] = sums/total
    # S(ranking, allowable safe count). Shapley averages the two possible
    # orders of swapping rankings and changing coverage.
    d00,d11 = pre['dangerous_miss'],post['dangerous_miss']
    d10 = counterfactual_miss(c1curve,coverage0,total)
    d01 = counterfactual_miss(c0curve,coverage1,total)
    ranking = .5*((d00-d10)+(d01-d11))
    coverage = .5*((d00-d01)+(d10-d11))
    assert np.allclose(ranking+coverage,d00-d11,equal_nan=True)
    decomposition = {k:dict(value=point(v),ci=ci(v)) for k,v in {
        'post_ranking_pre_coverage':d10,'pre_ranking_post_coverage':d01,
        'total_reduction':d00-d11,'ranking_component':ranking,'coverage_component':coverage}.items()}
    out = dict(scenes=n,counts={'pre':c0,'post':c1},metrics=compare(pre,post),
               coverage_decomposition=decomposition,planner_fallback='数据缺失。仅可计算缓存候选子集的零可行场景')
    by_scene = {v:dict(zip(ids,[{} for _ in ids])) for v in ('pre','post')}
    for ver in by_scene:
        by = mean_by_scene(n,ix,gen[ver],true)
        for k in by:
            for sid,val in zip(ids,by[k],strict=True):
                by_scene[ver][sid][k] = val
    return out,by_scene


def main():
    rows = [r for p in sorted((STAGE/'data/planner_audit').glob('*.json'))
            for r in json.loads(p.read_text())['rows']]
    assert len(rows)==2269 and len({r['scenario_id'] for r in rows})==48
    official = json.loads((STAGE/'results/planner_terminal_audit.json').read_text())
    design = dict(bootstrap=N_REPS,seed=SEED,limit=LIMIT,scene_count=48,candidate_count=len(rows),
                  auprc='Average precision (right-continuous step interpolation), average ranks for tied scores.',
                  pairing='Scene cluster resampled with all cached candidates and both predictions.',
                  scope='K=1 uses generator-specific candidate bank and real Q/C input. K>=3 cross-scores all generators on the same candidate bank. Terminal excludes candidates absorbed before the endpoint.',
                  threshold='Unsafe iff common measured horizon or tail cost + original frozen timeout target > cost limit.')
    result = {'design':design,'design_cells':{},'P1_minus_P0':{}}
    csv_rows = []
    for h in (1,3,4,5):
        for scope in (('sequence',) if h==1 else ('sequence','terminal')):
            label = f'{h}_{scope}'
            view = result['design_cells'][label] = {}
            grouped = {}
            for kind in KINDS:
                subset = [r for r in rows if r['horizon']==h and (h!=1 or r['generator']==kind)
                          and (scope=='sequence' or r['has_terminal_endpoint'])]
                view[kind],grouped[kind] = analyse(subset,kind,h,scope)
                expected = official['horizons'][str(h)][kind]
                metric = view[kind]['metrics']
                safety = expected[scope+'_safety']
                for ver in ('pre','post'):
                    assert abs(metric['false_safe'][ver]-safety[ver]['false_safe_rate'])<1e-10
                    if scope=='sequence':
                        orig = expected[ver]['sequence_ranking']['cost']
                        assert abs(metric['spearman'][ver]-orig['spearman'])<1e-10
                        assert abs(metric['top1_regret'][ver]-orig['top1_regret'])<1e-10
                for k,row in metric.items():
                    csv_rows.append([h,scope,kind,k,row['pre'],*row['pre_ci'],row['post'],*row['post_ci'],row['delta'],*row['delta_ci']])
            stats = result['P1_minus_P0'][label] = {}
            for ver in ('pre','post'):
                ids = sorted(set(grouped['P0'][ver])&set(grouped['P1'][ver]))
                w = scene_weights(len(ids))
                stats[ver] = {}
                for k in ('spearman','kendall','top1_regret','top1_true_cost'):
                    diffs = np.array([grouped['P1'][ver][s][k]-grouped['P0'][ver][s][k] for s in ids])
                    delta = sample_mean(w,diffs)
                    stats[ver][k] = dict(n=int(np.isfinite(diffs).sum()),delta=point(delta),ci=ci(delta))
            print(label,'complete',flush=True)
    (OUT/'candidate_diagnostics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    with (OUT/'candidate_diagnostics.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['K','scope','kind','metric','pre','pre_lower','pre_upper','post','post_lower','post_upper',
                         'delta_post_minus_pre','delta_lower','delta_upper'])
        writer.writerows(csv_rows)


if __name__=='__main__':
    main()
