"""Export small evidence bundle. Large training state and experience stay on the server."""
import io, json,tarfile,hashlib
from pathlib import Path
j=Path('job')
p=j/'evidence.tgz'
with tarfile.open(j/'evidence.new','w:gz',compresslevel=2) as tf:
    def add(f,n=None):
        if not f.is_file():return
        if n is None:tf.add(f,recursive=False);return
        with f.open('rb') as fd:
            info=tf.gettarinfo(fileobj=fd,arcname=f.as_posix())
            assert info.size>=n
            info.size=n
            tf.addfile(info,fd)
    for path in ['job/matched.json','job/current.json','job/comparison.json','job/report.json','job/serial.log','job/evals.log','job/watch.log']:
        add(Path(path))
    for a in ('D','B'):
        d=j/a
        ck=(d/'ck/latest.json').read_bytes()
        meta=json.loads(ck)
        t=tarfile.TarInfo(f'job/{a}/ck/latest.json');t.size=len(ck)
        tf.addfile(t,io.BytesIO(ck))
        for pattern in ('proof/*.json','proof/*.sha256','logs/*.log','logs/summary.jsonl','logs/packets.csv','logs/checkpoints.jsonl','logs/recover.jsonl','ck/full_*.json','run_id','*.json'):
            for f in d.glob(pattern):
                add(f,meta['offsets'].get(f.name))
        for f in (Path('eval_all')/a).glob('*.json'):
            if int(f.stem)<=meta['k']:
                add(f.with_suffix('.csv'));add(f)
p0=j/'evidence.new'
p0.replace(p)
print(hashlib.sha256(p.read_bytes()).hexdigest())
