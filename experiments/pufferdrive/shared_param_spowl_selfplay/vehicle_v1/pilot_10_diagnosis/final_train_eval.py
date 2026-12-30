"""Evaluate the unchanged final I policy on training-side close, angled goals."""
import csv,sys
from pathlib import Path
here=Path(__file__).resolve().parent
p10=here.parent/'pilot_10_retention'
sys.path.insert(0,str(p10))
import sim09 as sim
with (here/'training.csv').open() as f:
    ids=[int(r['map_id']) for r in csv.DictReader(f)
         if float(r['initial_distance'])<30 and abs(float(r['bearing_deg']))>=25]
assert set(ids)<=sim.trainids and len(ids)==742
records=[]
for seed in [909,910,911]:
    ck=p10/f'I{seed}/actor.pt'
    assert sim.digest(ck)==sim.load(p10/f'replication/I{seed}.json')['checkpoint']
    w=sim.get(ck)
    assert w['parent_id']==sim.digest(sim.PARENT)
    for j in range(0,len(ids),48):
        batch=ids[j:j+48]
        y,end=sim.drive(batch,w['head'],'train')
        records.extend(dict(seed=seed,map_id=i,outcome=u,steps=k) for i,u,k in zip(batch,y,end))
    print(seed,len(records),flush=True)
with (here/'final_train.csv').open('x',newline='') as f:
    writer=csv.DictWriter(f,list(records[0]))
    writer.writeheader()
    writer.writerows(records)
