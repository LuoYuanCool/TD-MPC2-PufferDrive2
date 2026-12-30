"""Read only the logged target track to plot start-relative coordinates."""
from pathlib import Path
import csv,json,struct
import numpy as np
here=Path(__file__).resolve().parent
val=Path(json.loads((here.parent/'manifests/fixed.json').read_text())['map_dir'])

def track(row):
    with (val/f"map_{int(row['map_id']):03d}.bin").open('rb') as f:
        raw,idx,n=struct.unpack('<16sii',f.read(24))
        assert raw.rstrip(b'\0').decode()==row['scenario_id']
        f.seek(n*4+8,1)
        for j in range(idx+1):
            _,kind,tid,k=struct.unpack('<4i',f.read(16))
            blob=f.read(k*32)
            f.seek(28,1)
    assert kind==1 and tid==int(row['track_id']) and k==91
    fields=np.frombuffer(blob,dtype='<f4',count=7*k).reshape(7,k).astype(float)
    assert np.frombuffer(blob,dtype='<i4',offset=28*k).all()
    x,y,_,_,_,_,yaw=fields
    c,s=np.cos(yaw[0]),np.sin(yaw[0])
    return np.stack([c*(x-x[0])+s*(y-y[0]),-s*(x-x[0])+c*(y-y[0]),np.unwrap(yaw)-yaw[0]],-1)

for split in ['replication','holdout']:
    with (here/(split+'_features.csv')).open() as f:
        rows=list(csv.DictReader(f))
    ids=[int(r['map_id']) for r in rows]
    paths=np.stack([track(r) for r in rows])
    with (here/(split+'_reference.npz')).open('xb') as f:
        np.savez_compressed(f,ids=ids,t=paths.astype(np.float32))
    print(split,paths.shape)
