"""The same initial bearing computed by eval06. No actions are taken."""
import math
from hold10 import sim,split,out,load,digest,csv,table
assert digest(split)==load(out/'identity.json')['sha']
with open(split) as f:
    sim.test={int(row['map_id']):row for row in csv.DictReader(f)}
rows=[]
ids=list(sim.test)
for j in range(0,len(ids),48):
    batch=ids[j:j+48];env=sim.new(batch,'test')
    try:
        for b,(i,(x,y,_,_,yaw)) in enumerate(zip(batch,env.motion())):
            gx,gy=env.dump(b)[0,18:20]
            assert abs(math.hypot(gx-x,gy-y)-float(sim.test[i]['initial_distance']))<.0002
            diff=math.atan2(gy-y,gx-x)-yaw
            rows.append(dict(**sim.test[i],bearing_deg=math.degrees(math.atan2(math.sin(diff),math.cos(diff)))))
    finally:env.close()
table(out/'angles.csv',rows)
print('large',sum(abs(r['bearing_deg'])>=25 for r in rows),'of',len(rows))
