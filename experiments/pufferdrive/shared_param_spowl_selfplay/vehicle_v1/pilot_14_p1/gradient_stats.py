"""Local reduction of gradient.py outputs. Run with python -B gradient_stats.py."""
from pathlib import Path
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent / 'out/gradient'
rng = np.random.default_rng(14140)
output, pairs, norms, counts = [], [], [], []


def rates(values, maps):
    """Paired map resampling preserves all draws and vehicles at each selected map."""
    _, index = np.unique(maps,return_inverse=True)
    sums = np.stack([np.bincount(index,weights=col) for col in values],axis=1)
    n = len(sums)
    draws = np.vstack([sums[rng.integers(n,size=(100,n))].sum(axis=1) for _ in range(30)])
    # The final two columns are the absolute gradients w.r.t. the mean and sample.
    boot = draws[:,1:-2]/draws[:,:1]
    ratio = draws[:,-2]/draws[:,-1]
    return np.quantile(np.column_stack((boot,ratio)),[.025,.975],axis=0).T


def describe(tag, part, subset, data, maps=None):
    for i, axis in enumerate(['accel','steer']):
        mu,pi,dm = data[:,i::2].T[:3].astype(float)
        row = dict(**tag, group=part, nodes=subset, axis=axis, observations=len(pi),
                   abs_mu_median=np.median(abs(mu)), abs_mu_p95=np.quantile(abs(mu),.95),
                   abs_pi_median=np.median(abs(pi)), sat_pi=(abs(pi)>.95).mean(),
                   jac_pi_mean=(1-pi**2).mean(), abs_dmu_mean=abs(dm).mean())
        if maps is not None:
            a,da = data[:,i::2].T[3:].astype(float)
            row.update(maps=len(np.unique(maps)), sat_a=(abs(a)>.95).mean(),jac_a_mean=(1-a**2).mean(),
                       abs_da_mean=abs(da).mean(), grad_ratio=abs(dm).sum()/abs(da).sum())
            ci = rates((np.ones(len(pi)),abs(pi)>.95,abs(a)>.95,abs(dm),abs(da)),maps)
            for k,(lo,hi) in zip(('sat_pi','sat_a','grad_ratio'),ci):
                row[k+'_lo'],row[k+'_hi'] = lo,hi
        output.append(row)


for src in ('I909_demo','D300_replay','C300_replay','D300_dev','C300_dev'):
    model,source = src.split('_')
    tag = dict(model=model,source=source)
    with np.load(folder/(src+'.npz')) as data:
        vals,ids = data['values'],data['ids']
        assert len(vals)==16
        if source=='demo':
            for name,sl in dict(all=slice(None),demo=slice(64),keep=slice(64,None),
                                priority=slice(64,80),reference=slice(80,None)).items():
                describe(tag,name,'BCE',vals[:,sl].reshape(-1,6))
        else:
            valid = data['valid']
            maps = ids[:,:,0] if source=='replay' else ids
            if source=='replay':
                with np.load(folder.parents[2]/'pilot14/out'/model/'stream0.npz') as p0:
                    np.testing.assert_array_equal(p0['indices'][:16],ids[:,:,2])
                assert (data['turn'].astype(int)+data['small']+data['long']==1).all()
            mid = np.broadcast_to(maps[:,None,:],valid.shape)
            groups = ['turn','small','long'] if source=='replay' else ['stable7','hard7','stable_turn','hard_turn']
            for name in ['all']+groups:
                m = valid if name=='all' else valid & data[name][:,None,:]
                ix = m[:,0]
                count = dict(**tag, group=name, observations=m.sum(), windows=ix.sum(),maps=np.unique(maps[ix]).size)
                if source=='replay':
                    count.update(unique_windows=np.unique(ids[:,:,2][ix]).size, episodes=np.unique(ids[:,:,1][ix]).size)
                else:
                    count.update(unique_windows=count['maps'])
                counts.append(count)
                describe(tag,name,'window_start',vals[:,0][m[:,0]],mid[:,0][m[:,0]])
                describe(tag,name,'all_valid',vals[m],mid[m])
    for (g,c), x in pd.read_csv(folder/(src+'_norms.csv')).groupby(['group','component']):
        assert len(x)==16
        norms.append(dict(**tag,group=g,component=c, batches=len(x),valid_sum=x.valid.sum(),
                          valid_median=x.valid.median(),norm_median=x.norm.median(),norm_mean=x.norm.mean(),
                          norm_sd=x.norm.std(),output_norm_median=x.output_norm.median()))
    for name, x in pd.read_csv(folder/(src+'_pairs.csv')).groupby('pair'):
        assert len(x)==16
        pairs.append(dict(**tag,pair=name,batches=len(x),nonzero=x.cos.count(),
                          negative=x.negative.sum(),conflict_rate=x.negative.mean(),
                          dot_mean=x['dot'].mean(),cos_median=x.cos.median(),cos_mean=x.cos.mean(),
                          cos_sd=x.cos.std(),cos_min=x.cos.min(),cos_max=x.cos.max()))

for name, table in [('outputs',output), ('pairs',pairs), ('norms',norms), ('counts',counts)]:
    pd.DataFrame(table).to_csv(folder/f'summary_{name}.csv',index=False)
