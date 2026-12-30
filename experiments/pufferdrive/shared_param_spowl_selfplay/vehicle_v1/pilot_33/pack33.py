"""Small, immutable transfer of evidence. Heavy states stay on the data disk."""
from pathlib import Path
import hashlib,tarfile,os,sys,json,io
from pulse33 import check
root=Path(__file__).resolve().parent
j=root/'job'
def save(full=False):
 name='evidence' if full else 'progress'
 tmp=j/(name+'.tmp')
 with tarfile.open(tmp,'w:gz',compresslevel=3) as z:
    def put(p,q):
        if p.is_file():z.add(p,arcname=str(q),recursive=False)
    for pat in ('proof/*.json','diagnosis/*.json','diagnosis/*.csv','proof/*.csv','proof/*.sha256','ck/*.json','*.json','run_id','run.log','queue.log','packet/*.json','eval_all/*.json','eval_all/*.csv'):
        for f in j.glob(pat):put(f,f.relative_to(j))
    logs='checkpoints.jsonl recover.jsonl summary.jsonl packets.jsonl follow.jsonl enroll.jsonl warnings.jsonl holdout.jsonl warm.log watch.log test.log iface.log exit.log'
    if full:logs+=' samples.jsonl steps.jsonl episodes.jsonl collection.jsonl committed.csv feedback.jsonl train.log eval.log sample.log'
    for f in logs.split():put(j/'logs'/f,'logs/'+f)
    if full:
        for f in (j/'packet').glob('*.audit'):put(f,f.relative_to(j))
        for f in (j/'snap').glob('*.pt'):
            if f.name in ('0.pt','350000.pt','ema.pt'):put(f,f.relative_to(j))
    for pat in ('*.py','*.md','*.sh','*.txt','P33/pilot_*/*.py','P33/pilot_*/configs/*.json','official/*.csv','official/lock.json','watch.json','split.json','rosters/legal.json'):
        for f in root.glob(pat):put(f,Path('code')/f.relative_to(root))
    d=json.dumps(check()).encode()
    it=tarfile.TarInfo('pulse.json');it.size=len(d);z.addfile(it,io.BytesIO(d))
 path=j/(name+'.tgz');os.replace(tmp,path)
 h=hashlib.sha256()
 with path.open('rb') as b:
    for block in iter(lambda:b.read(2**20),b''):h.update(block)
 print(h.hexdigest())
if __name__=='__main__':save('--full' in sys.argv)
