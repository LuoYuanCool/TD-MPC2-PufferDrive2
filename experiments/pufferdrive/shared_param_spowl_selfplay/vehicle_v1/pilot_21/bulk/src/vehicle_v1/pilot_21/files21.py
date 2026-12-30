"""Background hashes for the retained weights and the full resume anchors. Reuse identical inodes only."""
from pathlib import Path
import csv,json,time,os,fcntl,hashlib
from cohorts17 import write,read
R=Path(__file__).resolve().parent
out=R/'evidence/binaries.csv'
def key(p):
 s=p.stat()
 return f'{s.st_dev}.{s.st_ino}.{s.st_size}.{s.st_mtime_ns}'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as fp:
    while b:=fp.read(4194304):h.update(b)
 return h.hexdigest()
def run():
 lock=(R/'logs/binaries.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 seen={r['path']:r for r in read(out)} if out.exists() else {}
 while not (R/'logs/stop').exists():
    finish=(R/'logs/phase').read_text().strip()=='stage1_analysis'
    jobs=[]
    for a in ['D','A']:
        ck=R/a/'pilot_01/D/checkpoints'
        jobs.extend(ck.glob('resume-*.pt'))
        jobs.extend(ck.glob('anchor-*.pt'))
        jobs.extend(ck.glob('step-*.pt'))
        jobs.extend((R/'bulk'/a/'pairs').glob('[0-9]*.success.pt'))
    jobs.extend((R/'heldout/diagnostic').glob('*.pt'))
    if finish:
        jobs.extend([R/a/'pilot_01/D/checkpoints/resume.pt' for a in ['D','A']])
        jobs.extend((R/'bulk'/a/'pairs'/f'{k}.pt') for a in ('A','D') for k in range(100000,140000,1000))
    known={r['key']:r['sha256'] for r in seen.values()}
    for p in (R/'evidence/actionchecks').glob('*/*.json'):
        q=R/'bulk'/p.parent.name/'pairs'/p.with_suffix('.pt').name
        known[key(q)]=json.loads(p.read_text())['packet']
    for p in sorted(jobs,key=lambda x:-x.stat().st_mtime_ns):
        f=str(p);sig=key(p)
        if f in seen:assert sig==seen[f]['key'];continue
        h=known.get(sig) or digest(p)
        assert sig==key(p)
        seen[f]=dict(path=f,key=sig,bytes=p.stat().st_size,sha256=h)
        write(out,list(seen.values()))
        print('HASH',time.strftime('%F %T'),str(p.relative_to(R)),h)
        known[sig]=h
    if finish:break
    time.sleep(90)
if __name__=='__main__':run()
