"""Read only the last fully checkpointed prefix. No training imports."""
from pathlib import Path
import tarfile,hashlib,os,json,sys,io
label=sys.argv[1];assert label.isalnum()
j=Path('job');ck=json.loads((j/'ck/latest.json').read_text())
dest=j/'archive'/(label+'.tgz');tmp=dest.with_suffix('.tmp')
patterns=['*.py','*.sh','official/*','rosters/*','split.json','watch.json','P30/pilot_*/*.py','P30/pilot_*/configs/*.json',
 'job/proof/*','job/proof/rev1/*','job/eval/*','job/logs/*.log','job/logs/*.exit','job/logs/*.jsonl','job/logs/committed.csv','job/logs/packets.csv','job/proof/pack0-src/*','job/proof/sandbox*/*','job/run_id','clock30_plan.csv','job/packet/*.json','job/ck/*.json','job/*.json']
def status(stage):
 import time
 p=j/'archive.tmp';p.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),k=ck['k'],when=time.time(),label=label)))
 p.replace(j/'archive.json')
status('packing')
with tarfile.open(tmp,'w:gz',compresslevel=3) as tf:
 for pattern in patterns:
    for p in sorted(Path('.').glob(pattern)):
        if not p.is_file() or p.suffix=='.pt' or 'tmp.' in p.name or p.suffix=='.tmp' or p.is_symlink():continue
        name=p.as_posix()
        if p.parent==j/'logs' and p.name in ck['offsets']:
            if p.name=='episodes.jsonl' and not any((j/'proof'/n).exists() for n in ('final.json','stopped_verified.json')): continue
            n=ck['offsets'][p.name]
            with p.open('rb') as f:
                inf=tf.gettarinfo(fileobj=f,arcname=name);assert inf.size>=n;inf.size=n;tf.addfile(inf,f)
        elif name=='job/ck/latest.json':
            data=json.dumps(ck).encode();inf=tarfile.TarInfo(name);inf.size=len(data);tf.addfile(inf,io.BytesIO(data))
        else:tf.add(p,recursive=False)
os.replace(tmp,dest)
h=hashlib.sha256()
with dest.open('rb') as f:
 for b in iter(lambda:f.read(8<<20),b''):h.update(b)
status('complete');print(h.hexdigest(),dest)
