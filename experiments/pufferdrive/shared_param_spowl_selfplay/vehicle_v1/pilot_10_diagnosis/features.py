"""Post hoc scenario descriptors. Uses the native load_map_binary layout. No policy inputs."""
import csv, math, json, struct
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
v=here.parent
val=Path(json.loads((v/'manifests/fixed.json').read_text())['map_dir'])
cfg=json.loads((v/'manifests/census.json').read_text())
assert cfg['init_steps']==0 and cfg['dt']==.1 and cfg['goal_radius']==2

def describe(row):
    mid=int(row['map_id'])
    with (val/f'map_{mid:03d}.bin').open('rb') as f:
        raw,idx,n=struct.unpack('<16sii',f.read(24))
        assert raw.rstrip(b'\0').decode()==row['scenario_id'],(mid,raw,row['scenario_id'])
        f.seek(n*4,1)
        count,_=struct.unpack('<ii',f.read(8))
        others=[]
        for j in range(count):
            _,kind,tid,k=struct.unpack('<4i',f.read(16))
            assert kind in (1,2,3)
            blob=f.read(k*32)
            w,length,_,gx,gy,_,_=struct.unpack('<6fi',f.read(28))
            if j==idx:
                assert kind==1 and tid==int(row['track_id']) and k==91
                fields=np.frombuffer(blob,dtype='<f4',count=7*k).reshape(7,k).astype(float)
                valid=np.frombuffer(blob,dtype='<i4',offset=28*k).astype(bool)
                assert valid[0]
                goal=(gx,gy)
            elif kind==1 and struct.unpack_from('<i',blob,28*k)[0]:
                others.append((struct.unpack_from('<f',blob,0)[0],struct.unpack_from('<f',blob,4*k)[0]))
    x,y,_,vx,vy,_,yaw=fields
    dx,dy=goal[0]-x[0],goal[1]-y[0]
    d=math.hypot(dx,dy)
    theta=math.atan2(dy,dx)-yaw[0]
    assert abs(d-float(row['initial_distance']))<.001
    assert abs(math.remainder(math.degrees(theta)-float(row['bearing_deg']),360))<.01
    sep=[math.hypot(px-x[0],py-y[0]) for px,py in others]
    r=dict(map_id=mid,scenario_id=row['scenario_id'],track_id=row['track_id'],initial_distance=d,
           bearing_deg=float(row['bearing_deg']),v0=math.hypot(vx[0],vy[0]),long_v0=vx[0]*math.cos(yaw[0])+vy[0]*math.sin(yaw[0]),
           lat_goal=d*math.sin(theta),forward_goal=d*math.cos(theta),
           neighbors15=sum(z<15 for z in sep),neighbors30=sum(z<30 for z in sep),
           valid_log_steps=int(valid.sum()),log_yaw_change=None,log_max_change=None,log_length=None,log_first_goal=None,
           log_progress_2s=None,log_end_gap=None,log_start_speed05=None)
    if valid.all():
        turn=np.degrees(np.unwrap(yaw)-yaw[0])
        dist=np.hypot(x-goal[0],y-goal[1])
        hit=np.flatnonzero(dist<2)
        r.update(log_yaw_change=turn[-1],log_max_change=np.abs(turn).max(),log_length=np.hypot(np.diff(x),np.diff(y)).sum(),
                 log_first_goal=int(hit[0]) if len(hit) else None,log_progress_2s=math.hypot(x[20]-x[0],y[20]-y[0]),
                 log_end_gap=dist[-1],log_start_speed05=math.hypot(x[5]-x[0],y[5]-y[0])/.5)
    return r

for split in ['replication','holdout']:
    with (v/'pilot_10_retention'/split/'angles.csv').open() as f:
        data=[describe(row) for row in csv.DictReader(f)]
    print(split,len(data),sum(r['valid_log_steps']==91 for r in data),flush=True)
    with (here/(split+'_features.csv')).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(data[0]))
        writer.writeheader()
        writer.writerows(data)
