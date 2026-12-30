import numpy as np,json,csv
from locate import root
from cohorts17 import key,read,digest,write
from pathlib import Path
import os
def ci_matrix(d,n=10000):
    # Resample maps once across ALL nodes per draw. Columns are contrasts.
    N=len(d)
    rng=np.random.default_rng(191950)
    draws=[]
    for i in range(0,n,200):
        v=rng.integers(N,size=(200,N))
        draws.append(d[v].sum(1))
    return np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)
def acc(y):return (y==1)|(y==2)
def select():
    nodes=[30000,40000,50000]
    roster=read(root/'eval/rosters/dev.csv')
    assert len(set(map(key,roster)))==len(roster)==768
    sources={}
    def get(a,k):
        p=root/f'dev/{a}/{k}.csv'
        r=read(p)
        assert list(map(key,roster))==list(map(key,r))
        sources[str(p.relative_to(root))]=digest(p)
        assert sources[str(p.relative_to(root))]==json.loads(p.with_suffix('.json').read_text())['csv']
        return np.array([int(i['y']) for i in r])
    labels={a:np.stack([get(a,k) for k in nodes],1) for a in ('H','B0','B1','C0','C1')}
    ref=labels['H'];s=ref==0
    table=[]
    for a,y in labels.items():
        ok=y==0
        diff=np.stack([(ok.astype(float)-s).mean(1),(acc(y).astype(float)-acc(ref)).mean(1),ok.all(1).astype(float)-s.all(1)],1)
        lo,hi=ci_matrix(diff)
        net,da,dc=diff.sum(0)
        table.append(dict(arm=a,**{f'n{k}':int(np.sum(row==0)) for k,row in zip(nodes,y.T)},
            net=net,low=lo[0],high=hi[0],rescued=(ok&~s).sum()/3,lost=(s&~ok).sum()/3,
            crash=float(acc(y).sum()/3),dcrash=da,crash_lo=lo[1],crash_hi=hi[1],stable=int(ok.all(1).sum()),dstable=dc,
            preferred=bool(lo[0]>0 and da<1.e-7 and dc>=0),no_clear_harm=bool(lo[1]<=0)))
    pool=table[1:]
    preferred=[r for r in pool if r['preferred']]
    safe=[r for r in pool if r['no_clear_harm']]
    winner=max(preferred or safe or pool,key=lambda x:(x['net'],-x['dcrash'],x['stable'],-x['lost'],x['arm']=='B1'))
    a=winner['arm'];other=dict(B0='B1',B1='B0',C0='B1',C1='C0')[a]
    result=dict(full=[a,other],exploratory=not bool(preferred),all_risk_increase=not bool(safe),table=table,sources=sources)
    write(root/'selection.csv',table)
    p=root/'selection.json'
    if p.exists():assert json.loads(p.read_text())==result
    else:
        tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
        tmp.replace(p)
    print('SELECT',a,other,winner)
if __name__=='__main__':select()
