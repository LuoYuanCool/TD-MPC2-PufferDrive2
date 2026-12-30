"""Descriptive sensitivity checks on immutable saved paths only. No access to selection or optimizer."""
import json,csv,hashlib,glob
from pathlib import Path
import numpy as np,pandas as pd,torch
from collections import Counter
D=Path('posthoc');D.mkdir(exist_ok=True)
def table(f):return pd.read_csv('tables/'+f+'.csv',dtype={'scenario_id':str})
def wr(f,data):pd.DataFrame(data).to_csv(D/(f+'.csv'),index=False)
def load(f):return json.loads(Path(f).read_text())
def get(f):return torch.load(f,weights_only=False,map_location='cpu',mmap=True)
a=table('native').set_index('id')
def rec(k):return next(r for r in get(a.loc[k,'source']) if r['id']==k)
def win(m,typ):return w.loc[(m,typ)]
b=table('bounds').set_index('map_id')
w=table('selected').query('primary==1 and rule=="full"').set_index(['map_id','method'])
q=table('entry').query('primary==1')
ds=table('demo')
hs=table('heldout').query('focus==1 and rule=="full"')
recent=Counter();digest={}
for k in range(90000,100000,1000):
    f=Path('../pilot_20/bulk/D/pairs')/f'{k}.trace.json'
    digest[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    recent.update({r['m'] for r in load(f) if r['how']=='auto'})
(D/'recent.json').write_text(json.dumps(digest,indent=2))
x=table('screen');x['history_90_99']=x.map_id.map(lambda m:recent[m]);wr('history',x)
print('recent number of auto versions F S',*[Counter(x[x[l]==1].history_90_99) for l in ['F','S']])
# Which successful frozen old actions actually lie in the local action square?
r=[]
for i in q[q.reached==1].itertuples():
    m=i.map_id;z=b.loc[m];p=rec(i.auto);g=rec(i.old);t=i.q
    row=dict(map_id=m,L=i.L,layer=z.layer,old_success=int(win(m,'B1').y==0),C=int(win(m,'C').y==0),R=int(win(m,'R').y==0),actual_old_first=int(z.different))
    for label in ['A1','C','R']:
        v=g if label=='A1' else rec(win(m,label).id)
        if v['y']:continue
        end=int(z.t+1) if label=='A1' else t+v['L']
        delta=np.abs(v['a'][t:end]-v['pi'][t:end])
        first=np.abs(v['a'][t]-p['a'][t])
        row[label+'_first_long']=first[0];row[label+'_first_steer']=first[1]
        row[label+'_out']=int(first.max()>.180001)
        row[label+'_fraction_out']=float((delta.max(1)>.180001).mean())
    r.append(row)
v=pd.DataFrame(r);wr('geometry',v)
for k in ['A1','C','R']:
    print(k,v[k+'_out'].count(),v[k+'_out'].sum(),v[k+'_fraction_out'].median(),v[k+'_first_long'].median(),v[k+'_first_steer'].median())
print('B1 success and old first outside',v[v.old_success==1].A1_out.sum())
# Success at identical perturbation assignments vs success after an effective deviation.
rr=[]
for g in ds.itertuples():
    u=hs[(hs.map_id==g.map_id)&(hs.method=='R')&(~hs.test.isin(['clean','mix']))]
    vs=rec(g.live);n=u.set_index('test')
    actual=0
    for p in u.itertuples():
        if p.y==0 and not np.array_equal(vs['a'],rec(p.id)['a']):actual+=1
    rr.append(dict(map_id=g.map_id,L=g.L,teacher_frames=g.future+1,after=g.future,successful_perturbations=u.success.sum(),physically_changed_successes=actual,nominal_robust=int(u.success.sum()>=2),effective_robust=int(actual>=2),mix=int(g.my==0),off=int(table('after').query("teacher==@g.map_id and method=='R' and role=='same'").off.iloc[0])))
wr('D_labels',rr)
print(pd.DataFrame(rr).to_string(index=False))
u=hs[(hs.L>6)&(~hs.test.isin(['clean','mix']))].set_index(['map_id','test','method'])
cost=[]
for label in ['A1','B1','C','R']:
    t=u.xs(label,level=2);both=(t.y==0)&(u.xs('R',level=2).y==0)
    print(label,'both',both.sum(),(t.changed[both]-u.xs('R',level=2).changed[both]).mean())
    for z in ['B1','C','R']:
        a1=u.xs('A1',level=2);v=u.xs(z,level=2)
        m=(v.y==0)&(v.changed<a1.changed)&(v.cover<a1.cover)
        if label=='A1':cost.append(dict(method=z,n=len(m),strict_relative_perturbed_A1=m.sum(),success_shorter_than_L=((v.y==0)&(v.cover<v.L)).sum()))
wr('strict',cost)
print(cost)
print('day',pd.read_csv('tables/native.csv').seconds.sum())
