from pathlib import Path
import json,csv,os
base=Path(os.environ['A'])
root=base/'smoke/pufferinter'
root.mkdir(exist_ok=True,parents=True)
records=[]
for i in range(500):
    z=json.loads((base/f'coverage/{i:06d}.json').read_text())
    if not z['scores']:continue
    idx,track,score,lam=max(z['scores'],key=lambda q:q[2])
    name=f'map_{len(records):06d}.bin'
    if not (root/name).exists():(root/name).symlink_to(base/f'coverage/map_{i:06d}.bin')
    records.append((name,i,idx,z['sid'],track,score))
    if len(records)==112:break
with (root/'manifest.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['new_filename','source_index','ego_agent_idx','scenario_id','track_id','interactivity_score']);w.writerows(records)
