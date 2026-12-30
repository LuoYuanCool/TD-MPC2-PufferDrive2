"""Explicit allow-list, no model, simulator binaries, symlink recursion or old project modifications."""
from panel21 import *
import tarfile,io,hashlib,difflib
def package():
 tgt=R/'bulk/records21.tar.gz'
 assert get(out/'stage1_gate.json')['decision']=='FAIL'
 files={}
 def put(p,tag=None):
    if not p.is_file() or p.suffix in ('.pt','.lock','.so','.pyc','.tmp'):return
    name=tag or str(p.relative_to(R))
    assert '..' not in Path(name).parts and not name.startswith('/')
    files[name]=p
 for glob in ['*.py','*.json','*.csv','*.sh','logs/*','dev/*/*','diag/*/*','heldout/diagnostic/*.json','eval/rosters/dev.csv','eval/rosters/lock.json']:
    for p in R.glob(glob):put(p)
 for p in out.rglob('*'):put(p)
 for a in ('A','D','Old','Acheck','Twin','Split'):
    for glob in ('data/*','pilot_01/*.py','pilot_01/configs/*.json','pilot_01/D/logs/*','pilot_01/D/configs/*.json','pilot_01/common/logs/complete.json'):
        for p in (R/a).glob(glob):put(p)
    for p in (R/'bulk'/a/'pairs').glob('*.json'):put(p)
 for k in range(100000,140000,1000):
    for ext in ('.json','.trace.json'):
        put(R.parent/f'pilot_20/bulk/D/pairs/{k}{ext}',f'history/D20/pairs/{k}{ext}')
    put(R.parent/f'pilot_20/D/data/{k}.json',f'history/D20/data/{k}.json')
 old=R.parent/'pilot_20'
 for p in (old/'D/pilot_01/D/logs').glob('*.jsonl'):put(p,f'history/D20/logs/{p.name}')
 changes=[]
 for src,dst in [('D/pilot_01/train.py','D/pilot_01/train.py'),('extra20.py','pilot21.py'),('worker.py','worker21.py'),('rolling.py','rolling.py'),('audit20.py','audit20.py'),('locate.py','locate.py')]:
    put(old/src,'history/D20/code/'+src)
    changes.extend(difflib.unified_diff((old/src).read_text().splitlines(keepends=True),(R/dst).read_text().splitlines(keepends=True),'pilot_20/'+src,'pilot_21/'+dst))
 for g in ('C_v12/learner.py','C_v11/imagination.py','C_v11/readout.py','C_v6/cv6_model.py'):
    put(R.parent.parent/g,'dependencies/'+g)
 for p in (R/'D/pilot_01').glob('*.py'):put(p)
 stats={}
 def blob(name,b):
    stats[name]=hashlib.sha256(b).hexdigest()
    t=tarfile.TarInfo(name);t.size=len(b);tar.addfile(t,io.BytesIO(b))
 with tarfile.open(tgt.with_suffix('.partial'),'w:gz',compresslevel=4) as tar:
    for name,p in sorted(files.items()):blob(name,p.read_bytes())
    blob('comparison.patch',''.join(changes).encode())
    blob('SHA256SUMS',''.join(f'{s}  {n}\n' for n,s in stats.items()).encode())
 tgt.with_suffix('.partial').replace(tgt)
 print(tgt,len(stats),tgt.stat().st_size,digest(tgt))
if __name__=='__main__':package()
