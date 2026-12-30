"""CPU evaluation only. Attach a recorder to the unchanged Pilot10 simulator."""
import csv,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
p10=here.parent/'pilot_10_retention'
sys.path.insert(0,str(p10))
import sim09 as sim

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

new=sim.new
def capture(ids, split):
    env=new(ids,split)
    env_step=env.step_all_agents
    state=env.motion()
    data=np.full((len(ids),91,8),np.nan,np.float32)
    data[:,0,:5]=state
    data[:,0,5]=env.init_distances[:,0]
    blocks.append(data)
    tick=0
    def step(a,live):
        nonlocal tick
        out=env_step(a,live)
        tick+=1
        data[live,tick,:5]=out['motion'][live]
        data[live,tick,5]=out['kinematics']['goal_distance_m'][live,0]
        data[live,tick,6:]=a[live,0]
        return out
    env.step_all_agents=step
    return env

sim.new=capture
for split in sys.argv[1:]:
    src=p10/split
    sim.test={int(r['map_id']):r for r in read(src/'ids.csv')}
    ids=list(sim.test)
    for name in ['I909','I910','I911']:
        ck=p10/name/'actor.pt'
        assert sim.digest(ck)==sim.load(src/(name+'.json'))['checkpoint']
        w=sim.get(ck)
        assert w['parent_id']==sim.digest(sim.PARENT)
        expected=read(src/(name+'.csv'))
        assert ids==[int(r['map_id']) for r in expected]
        blocks=[]
        for i in range(0,len(ids),48):
            y,end=sim.drive(ids[i:i+48],w['head'],'test')
            ref=expected[i:i+48]
            for arr,k in [(y,'outcome'),(end,'steps')]:
                np.testing.assert_array_equal(arr,[int(row[k]) for row in ref])
            if i%768==0:print(split,name,i,flush=True)
        traces=np.concatenate(blocks)
        assert np.isfinite(traces[:,:,5]).sum()==sum(int(row['steps'])+1 for row in expected)
        with (here/f'{split}_{name}.npz').open('xb') as out:
            np.savez_compressed(out,ids=ids,t=traces)
        print(split,name,'matched',len(traces),flush=True)
