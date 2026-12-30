"""Save a reproducible read-only bundle. Large weights remain on the mounted volume."""
import io,os,sys,json,tarfile,hashlib
from pathlib import Path
home=Path(__file__).resolve().parent
os.chdir(home);d=Path('P26B');latest=json.loads((d/'restore/latest.json').read_text())
k=int(sys.argv[1]);assert 0<k<=latest['s']
fd=home/'bulk'/f'archive_{k}.tar.gz';idx={}
def store(f,data=None):
 name=str(f);assert not name.startswith(('/','..'))
 if data is None:data=Path(f).read_bytes()
 meta=tarfile.TarInfo(name);meta.size=len(data)
 out.addfile(meta,io.BytesIO(data));idx[name]=hashlib.sha256(data).hexdigest()
with tarfile.open(str(fd)+'.tmp','w:gz',compresslevel=3) as out:
 for pat in ['*.py','*.sh','*.json','P26B_clock.csv','official/*','rosters/*','P26B/pilot*/*.py','P26B/pilot*/configs/*.json','P26B/proof/**/*.json',
    'P26B/proof/*.py','P26B/proof/*.sha','P26B/proof/*.done','P26B/restore/*.json','P26B/split.json','P26B/heartbeat.json','P26B/progress.md','P26B/health.json',
    'P26B/tables/*.csv','P26B/counts/**/*.*','P26B/extra/**/*.*','P26B/eval/**/*.*','logs/*.log','P26B/logs/*.uncommitted.*','P26B/logs/clock.log','P26B/logs/health.jsonl','P26B/proof/input1.pt']:
    for f in sorted(home.glob(pat)):
        if f.is_file() and not f.name.endswith(('.tmp','.roll.pt')):store(f.relative_to(home))
 for n in ('committed.csv','events.jsonl','bridge.jsonl','feedback.jsonl','marks.jsonl','collect.jsonl','episodes.jsonl'):
    path=d/f'logs/{n}'
    with path.open('rb') as f:
        if n in ('committed.csv','events.jsonl','bridge.jsonl'):
            total={'committed.csv':k+1,'events.jsonl':k,'bridge.jsonl':1+(k-1)//64}[n]
            content=b''.join(f.readline() for _ in range(total));assert content.count(b'\n')==total
            store(path,content)
        else:
            data=f.read()
            if data:store(path,data[:data.rfind(b'\n')+1])
 for i in range(0,k,1000):
    for suffix in ('.json','.rank.json'):store(d/f'packets/{i}{suffix}')
 store('archive.json',json.dumps(dict(k=k,latest=latest,files=idx),indent=1).encode())
os.replace(str(fd)+'.tmp',fd)
print('ARCHIVE',k,fd,fd.stat().st_size,len(idx))
