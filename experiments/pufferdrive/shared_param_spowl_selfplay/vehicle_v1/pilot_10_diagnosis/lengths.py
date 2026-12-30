"""Read vehicle lengths from the exact map bytes for the two diagnosis subsets."""
from pathlib import Path
import struct,json,csv
here=Path(__file__).resolve().parent
root=Path(json.loads((here.parent/'manifests/fixed.json').read_text())['map_dir'])
with (here/'lengths.csv').open('x',newline='') as out:
    w=csv.writer(out)
    w.writerow(['split','map_id','scenario_id','track_id','length','width'])
    for split in ['replication','holdout']:
        with (here/f'{split}_features.csv').open() as f:
            for row in csv.DictReader(f):
                if float(row['initial_distance'])>=30 or abs(float(row['bearing_deg']))<25:continue
                mid=int(row['map_id'])
                with (root/f'map_{mid:03d}.bin').open('rb') as m:
                    raw,idx,n=struct.unpack('<16sii',m.read(24))
                    assert raw.rstrip(b'\0').decode()==row['scenario_id']
                    m.seek(n*4+8,1)
                    for _ in range(idx+1):
                        _,kind,tid,k=struct.unpack('<4i',m.read(16))
                        m.seek(k*32,1)
                        width,length,_,gx,gy,_,_=struct.unpack('<6fi',m.read(28))
                    assert kind==1 and tid==int(row['track_id']) and k==91
                    w.writerow([split,mid,row['scenario_id'],tid,length,width])
