"""Offline interventions on the 422 pre-existing WOMD tapes. No learning or online selection."""
import csv, sys
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent
p10 = here.parent/'pilot_10_retention'
data = here.parent/'pilot_10_diagnosis'
sys.path.insert(0,str(p10))
import sim09 as sim

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

name = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv)>2 else 422
rows = read(data/'feasibility_check.csv')[:limit]
sim.test = {int(r['map_id']):r for r in rows}
ids = list(sim.test)
with np.load(data/'feasibility.npz') as f:
    assert np.array_equal(f['ids'][:limit],ids)
    tape = f['actions'][:limit]
assert tape.shape==(limit,90,2) and np.max(abs(tape))<=1
ck = p10/name/'actor.pt'
head = sim.get(ck)
assert head['parent_id']==sim.digest(sim.PARENT)
history = {}
for split in {r['split'] for r in rows}:
    assert sim.digest(ck)==sim.load(p10/split/(name+'.json'))['checkpoint']
    for r in read(p10/split/(name+'.csv')):
        history[r['scenario_id']] = r
for r in rows:
    h=history[r['scenario_id']]
    assert h['map_id']==r['map_id'] and h['track_id']==r['track_id']
terms=['drive','flow','goal','risk','comfort','speed','collision_event','offroad_event']
@sim.torch.no_grad()
def run(start,mode,h):
    part=ids[start:start+48]
    n=len(part)
    e=sim.new(part,'test')
    try:
        y=np.full(n,-1)
        length=np.zeros(n,int)
        a=np.zeros((n,e.cap,2),np.float32)
        rewards=np.zeros((n,90,len(terms)),np.float32)
        controls=np.zeros((n,90,2),np.float32)
        for t in range(90):
            live=y<0
            if not live.any():break
            if t<h and mode=='both':
                a[live,0]=tape[start:start+n,t][live]
            else:
                x=sim.torch.from_numpy(e.actor_observations()[live,0])
                a[live,0]=sim.pi(sim.encode(x,sim.net,sim.m),head['head']).numpy()
                if t<h:
                    axis=0 if mode=='acc' else 1
                    a[live,0,axis]=tape[start:start+n,t,axis][live]
            controls[live,t]=a[live,0]
            o=e.step_all_agents(a,live)
            hit=o['events'][:,0]
            done=live&((hit>0)|o['terminated'][:,0].astype(bool)|o['truncated'][:,0].astype(bool))
            length[live]+=1
            y[done]=np.where(hit[done]>0,hit[done],np.where(o['reached'][done,0],0,3))
            if mode=='actor' or (mode=='both' and h==90):
                rewards[live,t]=np.stack([o['reward_terms'][k][live,0] for k in terms],1)
                assert np.allclose(rewards[live,t].sum(1),o['rewards_ddr'][live,0],atol=1e-6)
        assert np.isin(y,[0,1,2,3]).all()
        if mode=='actor' or (mode=='both' and h==90):
            ref = rows[start:start+n]
            if mode=='actor':
                src=[history[r['scenario_id']] for r in ref]
                expected=[(int(r['outcome']),int(r['steps'])) for r in src]
            else:
                expected=[(int(r['ref_result']),int(r['step'])) for r in ref]
            np.testing.assert_array_equal(np.column_stack([y,length]),expected)
        return y,length,rewards,controls
    finally:
        e.close()

modes=[('actor',0),('both',90)]+[('both',k) for k in [3,10,20,30,45,60]]+[(ax,k) for ax in ['acc','steer'] for k in [10,30,90]]
tag=name if limit==422 else f'{name}_smoke{limit}'
with (here/(tag+'.csv')).open('x',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['model','map_id','scenario_id','track_id','split','mode','h','outcome','steps'])
    for mode,h in modes:
        y,end,r,a=[np.concatenate(x) for x in zip(*(run(i,mode,h) for i in range(0,limit,48)))]
        if mode=='actor' or (mode=='both' and h==90):
            with (here/f'{tag}_{mode}.npz').open('xb') as dst:
                np.savez_compressed(dst,ids=ids,rewards=r,actions=a,terms=terms)
        for row,q,t in zip(rows,y,end):
            wr.writerow([name,row['map_id'],row['scenario_id'],row['track_id'],row['split'],mode,h,q,t])
        f.flush()
        print(tag,mode,h,np.bincount(y,minlength=4),flush=True)
