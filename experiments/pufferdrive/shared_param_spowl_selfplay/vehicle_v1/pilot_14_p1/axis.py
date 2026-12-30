"""Post hoc axis and ordering ablations on the same valid first second."""
from frozen import *
import sys
name=sys.argv[1]
ag=get_model(name)
directory,_=scenarios('dev')
H=10
folder=OUT/'handoff'
with (folder/'refs.csv').open() as f:rows=list(csv.DictReader(f))
use=[i for i,r in enumerate(rows) if int(r['end'])>H]
ref=np.load(folder/'refs.npz')['a'][use,:H]
rows=[rows[i] for i in use]
with (OUT/'womd'/f'{name}.csv').open() as f:
    orig={r['map_id']:r for r in csv.DictReader(f) if r['arm']=='A'}
assert all((r['scenario_id'],r['track_id'])==(orig[r['map_id']]['scenario_id'],orig[r['map_id']]['track_id']) for r in rows)
with (folder/f'{name}.csv').open() as f:
    pair={(r['map_id'],r['arm']):(int(r['y']),int(r['end'])) for r in csv.DictReader(f) if int(r['h'])==H}
out=[];tapes=[]
for arm in ['both','mean','reverse','acc','steer','sign','size','sign_acc','size_acc']:
    n=len(rows)
    a=np.zeros((n,90,2),np.float32)
    live=np.ones(n,bool); y=np.full(n,-1);end=np.zeros(n,int)
    e=environment(rows,directory)
    try:
        for t in range(90):
            if not live.any():break
            a[live,t]=policy(ag,e.actor_observations()[live,0])
            if t<H:
                if arm=='both':a[live,t]=ref[live,t]
                elif arm=='mean':a[live,t]=ref[live].mean(1,dtype=float)
                elif arm=='reverse':a[live,t]=ref[live,H-t-1]
                else:
                    k=int(arm not in ('acc','sign_acc','size_acc'))
                    raw=a[live,t,k]
                    target=ref[live,t,k]
                    if arm.startswith('sign'):target=np.copysign(np.abs(raw),target)
                    if arm.startswith('size'):target=np.copysign(np.abs(target),raw)
                    a[live,t,k]=target
            step=e.step_all_agents(a[:,t,None,:],live)
            hit=step['events'][:,0]
            done=live&((hit>0)|step['terminated'][:,0]|step['truncated'][:,0])
            end[done]=t+1
            y[done]=np.where(hit>0,hit,np.where(step['reached'][:,0],0,3))[done]
            live&=~done
    finally:e.close()
    assert (y>=0).all()
    if arm in ('mean','both','reverse'):
        ok=end>=H
        np.testing.assert_allclose(a[ok,:H].sum(1,dtype=float),ref[ok].sum(1,dtype=float),atol=1e-6)
    for i,r in enumerate(rows):
        old=orig[r['map_id']]
        if arm in ('both','mean'):
            previous=pair[r['map_id'],'G' if arm=='both' else 'Gmean']
            assert previous[0]==y[i] and abs(previous[1]-end[i])<=1
            if previous!=(y[i],end[i]):print('batch check',arm,r['map_id'],previous,(y[i],end[i]),flush=True)
        out.append(dict(model=name,arm=arm,source=r['source'],map_id=r['map_id'],scenario_id=r['scenario_id'],
           track_id=r['track_id'],old=old['y'],before=old['end'],y=y[i],end=end[i],early=int(end[i]<H)))
    tapes.append(a)
    print(name,arm,np.bincount(y,minlength=4),flush=True)
dest=OUT/'axis'
dest.mkdir(exist_ok=True)
np.savez_compressed(dest/f'{name}.npz',a=np.concatenate(tapes))
with (dest/f'{name}.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]); w.writeheader();w.writerows(out)
