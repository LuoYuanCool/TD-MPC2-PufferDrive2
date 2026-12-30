"""Read immutable data files only. Deduplicate anchors by inode and skip unfinished atomic temporary files."""
from pathlib import Path
import sys,json,os,hashlib,time,fcntl
from audit22 import H
lock=open('logs/inventory.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
log=Path('evidence/objects.jsonl')
known={}
if log.exists():
 for l in log.read_text().splitlines():
  r=json.loads(l);known[tuple(r['key'])]=r['sha']
def scan(final=False):
 for a in ('U','F','E','UE','Common','D20','Old','Ucheck','Fcheck','Echeck','Twin','Split','newprobe','panel.pt'):
  d=Path('bulk')/a
  paths=sorted(d.rglob('*.pt')) if d.is_dir() else [d]
  if final:paths+=list((Path('fast')/a).glob('*.pt'))
  for p in paths:
   if not p.is_file() or p.is_symlink() or p.name.startswith('.') or p.name=='resume-00100000.pt':continue
   if not final and p.name in ('previous.pt','rolling.pt','resume.pt'):continue
   def key():
    s=p.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
   k=key()
   if k in known:continue
   v=H(p)
   if k!=key():continue
   known[k]=v
   with log.open('a') as f:f.write(json.dumps(dict(key=k,sha=v,path=str(p.resolve()),size=k[2]))+'\n')
 print(time.ctime(),len(known),round(sum(k[2] for k in known)/1e9,2),flush=True)
while len(sys.argv)==1:
 scan()
 if Path('stage1_gate.json').exists() or Path('logs/inventory.finish').exists():break
 time.sleep(60)
scan(True)
print('DONE')
