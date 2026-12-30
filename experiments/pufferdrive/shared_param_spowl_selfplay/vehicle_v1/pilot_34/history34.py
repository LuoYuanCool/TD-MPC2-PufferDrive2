"""Isolated reads of historical scores. No trainer or models imported."""
import numpy as np,pandas as pd,json,hashlib
from pathlib import Path
H=Path('/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/pilot_33_compare')
A=Path('job/comparison')
P=H/'panel.npz'
with np.load(P,allow_pickle=False) as old:
    ids=old['ids'];scenarios=old['scenarios']
    hist={n:old[n] for n in old.files if '_' in n}
idx=pd.MultiIndex.from_arrays(ids.T)
def use(n,v):
    if n in hist:assert np.array_equal(hist[n],v),(n,(hist[n]!=v).sum())
    assert np.isin(v,[0,1,2,3]).all()
    hist[n]=v.astype('i1')
d=pd.read_csv(A/'outcomes.csv')
assert np.array_equal(d[['map_id','track_id','sdc']].values,ids)
for key in d.columns[5:]:
    a,k=key.split('_')
    use(a+'_'+str(int(k)*1000),d[key].to_numpy())
for file in A.glob('D_*_base.npz'):
    p=np.load(file,allow_pickle=False);m=p['meta']
    assert str(p['mode'])=='base' and np.array_equal(m[:,[0,1,3]],ids)
    use('31_'+str(int(p['k'])),m[:,6])
for f in Path('../pilot_33/job/eval_all').glob('*.csv'):
    if not f.stem.isdigit():continue
    q=pd.read_csv(f,dtype={'scenario_id':str}).set_index(['map_id','track_id','sdc']).loc[idx]
    assert np.array_equal(q.scenario_id,scenarios)
    use('33_'+f.stem,q.y.to_numpy())
fixed=np.logical_and.reduce([hist[f'{a}_{k}000']==0 for a in (29,31,32,33) for k in (30,31)])
assert fixed.sum()==2334
rows=[]
for key,y in hist.items():
    a,k=key.split('_')
    rows.append([int(a),int(k),*np.bincount(y,minlength=4),True])
for r in pd.read_csv(A/'29_31_later.csv').itertuples():
    if r.arm=='30':continue
    a=31 if r.arm=='D' else int(r.arm);k=r.k*1000;key=f'{a}_{k}'
    if key in hist:assert np.array_equal(np.bincount(hist[key],minlength=4),[r.success,r.col,r.off,r.timeout]),key
    else:rows.append([a,k,r.success,r.col,r.off,r.timeout,False])
scores=pd.DataFrame(rows,columns=['arm','step','success','collision','offroad','timeout','per_car']).sort_values(['arm','step'])
scores.to_csv(A/'history.csv',index=False)
for a in [29,31,32,33]:
    z=scores[scores.arm==a];u=z[z.step.between(30000,40000)]
    ok=np.logical_and.reduce([hist[f'{a}_{k}000']==0 for k in range(32,41)])
    print(a,'points',len(z),'30-40k',round(u.success.mean()/48.61,2),'fixed',int((ok&fixed).sum()),'peak',z.success.max(),'60-80k n',len(z[z.step.between(60000,80000)]))
np.savez_compressed(A/'verified.npz',ids=ids,scenarios=scenarios,fixed=fixed,**hist)
(A/'sources.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [P,H/'provenance.json',*A.glob('D*.npz'),A/'outcomes.csv',A/'29_31_later.csv',A/'verified.npz']},indent=2))
