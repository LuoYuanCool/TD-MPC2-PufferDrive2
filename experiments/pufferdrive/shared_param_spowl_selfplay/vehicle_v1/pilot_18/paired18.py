"""Paired map bootstrap. One row per unique SDC scenario, all five policies kept together."""
import json
import numpy as np
from cohorts17 import OUT, read, write, digest, key
from track18 import labels
rng=np.random.default_rng(18003)
names=['A','B','C','D','I909']
metrics=['safe','collision','offroad','timeout','accident','early20']
def ci(x):
    v,k=np.unique(x,axis=0,return_counts=True)
    # Resample complete rows, compressing identical statistic vectors without dropping any maps.
    sims=rng.multinomial(len(x),k/len(x),size=20000)
    return np.percentile((sims@v)*(100./len(x)),[2.5,97.5],axis=0)
def main():
    lock=json.loads((OUT/'rosters/lock.json').read_text())
    scores=[]
    pairs=[]
    for s,n in lock['sizes'].items():
        ro=OUT/f'rosters/{s}.csv'
        cases=read(ro)
        assert digest(ro)==lock['hashes'][s] and len(cases)==len({r['scenario_id'] for r in cases})==n
        for t in ['womd','self']:
            folder=OUT/s/t
            keys=[key(r) for r in cases]
            y={};steps={}
            for a in names:
                p=folder/f'{a}.csv'
                m=json.loads(p.with_suffix('.json').read_text())
                assert m['output']==digest(p) and m['manifest']==lock['hashes'][s]
                data=read(p)
                assert list(map(key,data))==keys
                y[a]=np.array([int(r['outcome']) for r in data])
                steps[a]=np.array([int(r['steps']) for r in data])
                assert list(np.bincount(y[a],minlength=4))==m['counts']
            mask=labels(cases)
            mask.update(A_success=y['A']==0,A_failure=y['A']!=0)
            write(folder/'paired.csv',[dict(**row,**{k:int(z[i]) for k,z in mask.items()},
                **{a:int(y[a][i]) for a in names},**{a+'_steps':int(steps[a][i]) for a in names})
                for i,row in enumerate(cases)])
            for label,take in mask.items():
                count=int(take.sum())
                if not count:continue
                meta=dict(split=s,traffic=t,subset=label,n=count)
                values={}
                for a in names:
                    q=y[a][take]
                    acc=np.isin(q,[1,2])
                    v=np.stack([q==k for k in range(4)]+[acc,acc&(steps[a][take]<=20)],axis=1).astype(float)
                    values[a]=v
                    lo,hi=ci(v)
                    row=dict(**meta,arm=a)
                    for i,k in enumerate(metrics):
                        row.update({k:int(v[:,i].sum()),k+'_pct':100*v[:,i].mean(),k+'_lo':lo[i],k+'_hi':hi[i]})
                    scores.append(row)
                for a,ref in [('B','A'),('C','A'),('D','A'),('C','B'),('D','C'),('D','B'),('A','I909'),('B','I909'),('C','I909'),('D','I909')]:
                    b,u=y[ref][take],y[a][take]
                    gain=(b!=0)&(u==0)
                    loss=(b==0)&(u!=0)
                    trans=np.bincount(4*b+u,minlength=16).reshape(4,4)
                    shared=(b==0)&(u==0)
                    dt=steps[a][take][shared]-steps[ref][take][shared]
                    row=dict(**meta,pair=a+'-'+ref,old=int((b==0).sum()),new=int((u==0).sum()),
                        retained=int(shared.sum()),gain=int(gain.sum()),loss=int(loss.sum()),
                        net=int(gain.sum()-loss.sum()),safe_to_collision=int(trans[0,1]),safe_to_offroad=int(trans[0,2]),
                        safe_to_accident=int(trans[0,1:3].sum()),safe_to_timeout=int(trans[0,3]),
                        timeout_to_accident=int(trans[3,1:3].sum()),accident_to_timeout=int(trans[1:3,3].sum()),
                        timeout_to_safe=int(trans[3,0]),same_success_dt_sec=float(dt.mean()*.1) if len(dt) else '')
                    assert row['net']==row['new']-row['old']
                    diff=np.column_stack((values[a]-values[ref],gain,loss))
                    lo,hi=ci(diff)
                    for j,k in enumerate(metrics+['gain','loss']):
                        row.update({k+'_pp':100*diff[:,j].mean(),k+'_lo':lo[j],k+'_hi':hi[j]})
                    row.update({f'n{i}{j}':int(trans[i,j]) for i in range(4) for j in range(4)})
                    pairs.append(row)
            print(s,t,'paired',n,[(a,int((v==0).sum())) for a,v in y.items()],flush=True)
    write(OUT/'scores.csv',scores)
    write(OUT/'pairs.csv',pairs)
if __name__=='__main__':main()
