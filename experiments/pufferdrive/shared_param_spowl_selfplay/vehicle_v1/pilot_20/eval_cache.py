"""Immutable, byte-checked NVMe copy for repeated evaluation only."""
import json,os,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
cache=root/'cache'/'eval'
def use(sim):
    if (cache/'ready').is_file():sim.TROOT=str(cache)

if __name__=='__main__':
    cache.mkdir(exist_ok=True)
    source=Path(json.loads((root.parent/'manifests/train.json').read_text())['map_dir'])
    for i in range(10000):
        p=cache/f'map_{i:03d}.bin'
        if not p.is_symlink() and not p.is_file():p.symlink_to(source/p.name)
    (cache/'ready').touch()
    pool=json.loads((root/'split.json').read_text())
    for key in ['confirm','diagnostic','dev']:
        for i in pool[key]:
            p=cache/f'map_{i:03d}.bin'
            if not p.is_symlink():continue
            if shutil.disk_usage(cache).free<9*2**30:raise SystemExit(1)
            tmp=p.with_suffix('.buf')
            b=(source/p.name).read_bytes()
            tmp.write_bytes(b)
            assert tmp.read_bytes()==b
            os.replace(tmp,p)
        print('cached',key,len(pool[key]),flush=True)
