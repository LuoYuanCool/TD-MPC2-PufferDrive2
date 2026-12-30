"""Historical training-set coverage only. No rollout, no policy update."""
import csv,json,math,struct
from pathlib import Path
import numpy as np
import torch
here=Path(__file__).resolve().parent
v=here.parent
val=Path(json.loads((v/'manifests/train.json').read_text())['map_dir'])
with (v/'manifests/train.csv').open() as f:
    meta={int(r['map_id']):r for r in csv.DictReader(f) if r['is_sdc']=='True' and r['starts_inside_goal_radius']=='False'}
with np.load(v/'pilot_08_avc/data/train.npz') as data:
    results=dict(zip(map(int,data['maps']),map(int,data['baseline'])))
assert len(results)==7953
def describe(mid):
    row=meta[mid]
    with (val/f'map_{mid:03d}.bin').open('rb') as f:
        raw,idx,n=struct.unpack('<16sii',f.read(24))
        assert raw.rstrip(b'\0').decode()==row['scenario_id']
        f.seek(n*4+8,1)
        for j in range(idx+1):
            _,kind,tid,k=struct.unpack('<4i',f.read(16))
            blob=f.read(k*32)
            w,length,_,gx,gy,_,_=struct.unpack('<6fi',f.read(28))
    assert kind==1 and tid==int(row['track_id'])
    x,y,_,vx,vy,_,yaw=np.frombuffer(blob,dtype='<f4',count=7*k).reshape(7,k).astype(float)
    d=math.hypot(gx-x[0],gy-y[0])
    assert abs(d-float(row['initial_distance']))<.001
    angle=math.degrees(math.remainder(math.atan2(gy-y[0],gx-x[0])-yaw[0],2*math.pi))
    return dict(map_id=mid,scenario_id=row['scenario_id'],track_id=tid,initial_distance=d,bearing_deg=angle,
                v0=math.hypot(vx[0],vy[0]),base=results[mid])
def save(name,rows):
    with (here/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
records=[]
for seed in [909,910,911]:
    for epoch in range(6):
        src=v/f'pilot_10_retention/I{seed}/data{epoch}.pt'
        data=torch.load(src,map_location='cpu',weights_only=True)
        for cat in ['rows','extra']:
            for row in data[cat]:
                mid=int(row['map_id'])
                assert results[mid]!=0
                records.append(dict(seed=seed,stage=epoch+1,kind=cat,map_id=mid,before=row['before'],tried=row['tried'],selected=row['selected']))
assert len(records)==1234*6
save('query.csv',records)
print('records',len(records),flush=True)
save('training.csv',[describe(mid) for mid in results])
print('training',len(results),flush=True)
