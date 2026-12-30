"""Prefetch immutable, sealed sampler JSON while training. No checkpoint or model access."""
from pathlib import Path
import hashlib,json,time,fcntl
root=Path('json_cache');root.mkdir(exist_ok=True)
lk=(root/'read.lock').open('a')
fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
def rd(f):return json.loads(f.read_text())
idx=root/'map.json'
manifest=rd(idx) if idx.exists() else {}
while True:
    done=True
    for arm in ('P25A','P25B'):
        last=rd(Path(arm)/'evidence/latest.json')['step']//1000
        done=done and last==140
        for k in range(100,last):
            for f in sorted((Path(arm)/'fast/pairs').glob(str(k)+'000*.json')):
                if str(f) in manifest:continue
                a=f.stat();b=f.read_bytes();assert f.stat().st_mtime_ns==a.st_mtime_ns
                json.loads(b)
                p=root/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
                manifest[str(f)]=[a.st_size,a.st_mtime_ns,hashlib.sha256(b).hexdigest()]
            tmp=idx.with_suffix('.tmp');tmp.write_text(json.dumps(manifest));tmp.replace(idx)
    print(time.ctime(),len(manifest),flush=True)
    if done:break
    time.sleep(90)
