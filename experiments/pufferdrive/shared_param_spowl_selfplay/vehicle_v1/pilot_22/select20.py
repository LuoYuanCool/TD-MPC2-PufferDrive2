"""Locked, paired 50k gate. Decisions are made before long stages and external evaluation."""
import json
import numpy as np
from locate import root
from cohorts17 import read,write,key,digest

arms=['H','A','B','C','D']
nodes=[10000,20000,30000,40000,50000]
pairs=[('D','H'),('D','C'),('C','B'),('B','A'),('D','A'),('C','H')]
table=[];summary=[];sources={}
def matrix(a,pool):
    refs=[];data=[]
    for k in nodes:
        p=root/pool/a/f'{k}.csv'
        assert digest(p)==json.loads(p.with_suffix('.json').read_text())['csv']
        sources[str(p.relative_to(root))]=digest(p)
        rows=read(p)
        if not refs:refs=list(map(key,rows))
        assert refs==list(map(key,rows))
        data.append([int(r['y']) for r in rows])
    ok=np.array(data).T==0
    crash=np.isin(np.array(data).T,[1,2])
    assert len(refs)==(768 if pool=='dev' else 512)
    return refs,dict(success=ok[:,2:].mean(1),crash=crash[:,2:].mean(1),triple=ok[:,2:].all(1),
       old_crash=(ok[:,1:4]&crash[:,2:]).mean(1),old_loss=(ok[:,1:4]&~ok[:,2:]).mean(1),
       stable_new=(~ok[:,1]&ok[:,2:].all(1)),after3=((ok[:,:3].all(1)&~ok[:,3]).astype(int)+(ok[:,1:4].all(1)&~ok[:,4])),
       after3_n=ok[:,:3].all(1).astype(int)+ok[:,1:4].all(1))

def probe(a,pool):
    out=[];refs=[]
    for k in nodes[2:]:
        p=root/'diag'/a/f'{k}_{pool}_50000.csv';rows=read(p)
        sources[str(p.relative_to(root))]=digest(p)
        if not refs:refs=[r['sid'] for r in rows]
        assert refs==[r['sid'] for r in rows] and len(refs)==len(set(r['mid'] for r in rows))
        r=np.array([x['side']=='rescue' for x in rows])
        f=lambda name:np.array([float(x[name]) for x in rows])
        good=f('real_P_good');bad=f('real_P_bad')
        out.append(dict(recognition=(good>bad)[r],release=(bad>good)[~r],calibration=((good-1)**2+bad**2)/2,
            conversion=(f('autonomous')==0)[r],less=(f('prefix')==0)[r],preference=(f('dist_good')<f('dist_bad'))[r]))
    return refs,{k:np.mean([o[k] for o in out],0) for k in out[0]}

def compare(fn,pool):
    values={};ref=None
    for a in arms:
        keys,v=fn(a,pool)
        if ref is not None:assert ref==keys
        ref=keys;values[a]=v
        for key,x in v.items():summary.append(dict(pool=pool,arm=a,metric=key,n=len(x),mean=float(x.mean()),total=float(x.sum())))
    for a,b in pairs:
        for name,x in values[a].items():
            y=values[b][name];d=x.astype(float)-y.astype(float)
            rng=np.random.default_rng(20261223)
            ci=np.concatenate([d[rng.integers(len(d),size=(250,len(d)))].mean(1) for i in range(40)])
            l,h=np.percentile(ci,[2.5,97.5])
            table.append(dict(pool=pool,contrast=a+'-'+b,metric=name,maps=len(d),mean=float(d.mean()),low=l,high=h))
for pool in ['dev','confirm']:compare(matrix,pool)
for pool in ['diagnostic','confirm']:compare(probe,pool)

def repeated(pair,metric,bigger=True):
    data=[r for r in table if r['contrast']==pair and r['metric']==metric]
    assert len(data)==2
    return all(x['high']<0 if bigger else x['low']>0 for x in data)

def harm(pair):
    return [m for m,higher in [('crash',False),('success',True),('triple',True),('old_crash',False)] if repeated(pair,m,higher)]+(
          ['recognition_and_conversion'] if repeated(pair,'recognition') and repeated(pair,'conversion') else [])
flags={p:harm(p) for p in ['D-H','D-C','C-H','C-B']}
halt=flags['D-H'] or [v for v in flags['D-C'] if v in ('triple','old_crash','crash')]
order=[] if halt else ['D']+([] if flags['C-H'] or 'recognition_and_conversion' in flags['C-B'] else ['C'])
report=dict(full=order,flags=flags,gate='diagnose' if halt else 'no replicated harm, continue; effectiveness not established',
            nodes=nodes[2:],source=sources,bootstrap=10000)
write(root/'gate.csv',table);write(root/'early.csv',summary)
(root/'selection.json').write_text(json.dumps(report,indent=2))
print('GATE',flags,order)
if halt:raise SystemExit(34)
