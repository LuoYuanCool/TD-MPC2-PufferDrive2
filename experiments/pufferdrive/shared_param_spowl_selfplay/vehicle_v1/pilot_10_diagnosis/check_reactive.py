"""Feasibility only, logged target controls, reactive Pilot10-I peers. Not a policy score."""
import os, csv, json, hashlib
from pathlib import Path
os.environ['P11_WOMD']='0'
import numpy as np
from frozen import I, get_model, environment, policy, model11
here=Path(__file__).resolve().parent
model11.env._private_bridge.__globals__['BUILD']=here/'cache'
directory=json.loads((here.parent/'manifests/fixed.json').read_text())['map_dir']
with (here/'lengths.csv').open() as f:info=list(csv.DictReader(f))
with np.load(here/'feasibility.npz') as f:
    commands=f['actions']
    assert np.array_equal(f['ids'],[int(r['map_id']) for r in info])
results=[]
for seed in [909,910,911]:
    name='I'+str(seed)
    ck=I/name/'actor.pt'
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==json.loads((ck.parent/'done.json').read_text())['actor']
    ag=get_model(name)
    for b in range(0,len(info),16):
        rows=info[b:b+16]
        e=environment(rows,directory)
        try:
            idx=np.arange(len(rows))
            s=e.targets.astype(int)
            active=e.active_mask.astype(bool)
            assert active[idx,s].all()
            y=np.full(len(rows),-1)
            steps=np.zeros(len(rows),int)
            for t in range(90):
                live=y<0
                act=active&live[:,None]
                a=np.zeros((*active.shape,2),np.float32)
                a[act]=policy(ag,e.actor_observations()[act])
                a[idx[live],s[live]]=commands[b+idx[live],t]
                assert np.isfinite(a).all() and np.abs(a).max()<=1
                o=e.step_all_agents(a,live)
                hit=o['events'][idx,s]
                done=live&((hit>0)|o['terminated'][idx,s]|o['truncated'][idx,s])
                y[done]=np.where(hit>0,hit,np.where(o['reached'][idx,s],0,3))[done]
                steps[live]+=1
                if (y>=0).all():break
            assert (y>=0).all()
            for i,row in enumerate(rows):
                results.append(dict(map_id=row['map_id'],scenario_id=row['scenario_id'],track_id=row['track_id'],
                                    seed=seed,outcome=y[i],step=steps[i]))
        finally:e.close()
    print(name,np.bincount([r['outcome'] for r in results if r['seed']==seed],minlength=4),flush=True)
    del ag
with (here/'reactive_check.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,list(results[0]))
    w.writeheader()
    w.writerows(results)
