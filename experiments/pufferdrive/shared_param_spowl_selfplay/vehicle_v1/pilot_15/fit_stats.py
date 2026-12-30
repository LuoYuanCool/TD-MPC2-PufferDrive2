"""Local P1 reduction. Example: python -B fit_stats.py I909 I910 I911."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent/'out'
parents = sys.argv[1:]
comparisons = ['BA','CB','DB','DC','DE','DA','EB']
rng = np.random.default_rng(15008)
fit, weights, grad = [], [], []
manifest = pd.read_csv(out/'train.csv').set_index('map_id',verify_integrity=True)

for name in parents:
    root = out/name
    with np.load(root/'plan.npz') as p, np.load(root/'pred.npz') as q:
        mid,n,d,c = [p[k] for k in ('mid','n','delta','credit')]
        y = q['target'].astype(float)
        valid = np.arange(c.shape[1])[None,:] < n[:,None]
        g = dict(full=valid,entry=np.arange(c.shape[1])[None,:]==0,key=c>0,
                 high=c>=.5,low=(c>0)&(c<.5),zero=c==0,positive=d>0,negative=d<0)
        err = {a:np.abs(q[a]-y).mean(-1) for a in 'ABCDE'}
        for label,flag in g.items():
            mask = valid & flag
            use = mask.any(1)
            if not use.any():
                continue
            x = manifest.loc[mid[use],['scenario_id','track_id']].reset_index()
            x['parent'],x['subset'],x['frames'] = name,label,mask.sum(1)[use]
            for a in err:
                x[a] = ((err[a]*mask).sum(1)[use]/x.frames)
            fit.append(x)
        draws = np.bincount(p['segment'].ravel(),minlength=len(mid))
        assert draws.max()-draws.min()<=1
        np.testing.assert_array_equal(np.sort(p['D'],1),np.sort(p['E'],1))
        for a in 'BCDE':
            w = p[a]
            # At the common parent, sum over the two absolute derivatives of the
            # mean-axis BCE w.r.t. mu is exactly frame MAE. No optimizer involved.
            key = valid & (c>0)
            weights.append(dict(parent=name,arm=a,segments=len(mid),frames=n.sum(),
                    min_draws=draws.min(),max_draws=draws.max(),
                    nonuniform=(np.abs(w-p['B']).max(1)>1e-7).sum(),
                    differs_from_D=(np.abs(w-p['D']).max(1)>1e-7).sum(),
                    effective_length_ratio=(1/(n*(w*w).sum(1))).mean(),
                    key_mass=(w*key).sum(1).mean(),key_init_mu_grad=(err['A']*w*key).sum(1).mean(),
                    all_init_mu_grad=(err['A']*w).sum(1).mean()))
    steps = pd.read_csv(root/'steps.csv')
    for a,t in pd.read_csv(root/'grad.csv').groupby('arm'):
        s = steps[steps.arm==a]
        assert len(t)==16 and len(s)==256
        grad.append(dict(parent=name,arm=a,batches=len(t),negative=(t.dot_dk<0).sum(),
                         clipped=(s.norm>1).sum(),adam_median=s.adam.median(),distance=s.displacement.iloc[-1],
                         **{k:t[k].median() for k in ['gd','gk','gt','cos_dk','cos_td','cos_tk','cos_ad','cos_ak','cos_at']}))

raw = pd.concat(fit,ignore_index=True)
raw.to_csv(out/'fit_maps.csv',index=False)
pd.DataFrame(weights).to_csv(out/'fit_reweight.csv',index=False)
pd.DataFrame(grad).to_csv(out/'fit_grad.csv',index=False)
rows = []
for name in parents+(['pooled'] if len(parents)>1 else []):
    table = raw if name=='pooled' else raw[raw.parent==name]
    for subset,t in table.groupby('subset'):
        # One vote per map, including maps recovered for more than one parent.
        x = t.groupby('map_id')[list('ABCDE')].mean()
        change = np.array([x[a]-x[b] for a,b in comparisons]).T
        boot = np.vstack([change[rng.integers(len(x),size=(250,len(x)))].mean(1) for _ in range(20)])
        interval = np.percentile(boot,[2.5,97.5],axis=0).T
        for j,(a,b) in enumerate(comparisons):
            rows.append(dict(parent=name,subset=subset,maps=len(x),segments=len(t),frames=t.frames.sum(),
                             contrast=f'{a}-{b}',old_mae=x[b].mean(),new_mae=x[a].mean(),
                             delta=change[:,j].mean(),lo=interval[j,0],hi=interval[j,1],
                             improved=(x[a]<x[b]).sum(),halved=(x[a]<.5*x[b]).sum()))
pd.DataFrame(rows).to_csv(out/'fit_pairs.csv',index=False)
