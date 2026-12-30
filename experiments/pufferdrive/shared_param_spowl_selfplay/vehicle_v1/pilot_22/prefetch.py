"""Read-only NVMe cache for identical training binaries on a busy data disk."""
from pathlib import Path
import os,shutil,json,time
import numpy as np
root=Path(__file__).resolve().parent
pool=json.loads((root/'split.json').read_text())['uniform']
source=Path(json.loads((root.parent/'manifests/train.json').read_text())['map_dir'])
local=root/'cache'/'uniform'
local.mkdir(exist_ok=True)
for i in range(10000):
    out=local/f'map_{i:03d}.bin'
    if not out.is_symlink() and not out.is_file():out.symlink_to(source/out.name)
(local/'ready').touch()
order={}
for k in range(6000,350000,1000):
    for i in np.random.default_rng(2026122300+k).permutation(pool).tolist()[:128]:order.setdefault(i,k)
for i in pool:order.setdefault(i,0)
n=total=0
for i,k in order.items():
    out=local/f'map_{i:03d}.bin'
    if not out.is_symlink():continue
    if shutil.disk_usage(local).free<10*2**30:break
    data=(source/out.name).read_bytes()
    tmp=local/(out.name+'.tmp')
    tmp.write_bytes(data)
    assert tmp.read_bytes()==data
    os.replace(tmp,out)
    total+=len(data);n+=1
    if n%128==0:print('MAP_CACHE',n,k,total,time.time(),flush=True)
print('DONE',n,total)
