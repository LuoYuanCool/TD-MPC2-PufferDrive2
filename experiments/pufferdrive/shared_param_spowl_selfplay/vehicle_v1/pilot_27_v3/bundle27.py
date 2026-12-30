"""Read only. Package committed logs or checkpoints for the D drive. No learner imports."""
from pathlib import Path
import sys,os,hashlib,json,tarfile
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
    for z in iter(lambda:f.read(1<<20),b''):h.update(z)
 return h.hexdigest()
n=int(sys.argv[1]);mode=sys.argv[2];lo=int(sys.argv[3]) if len(sys.argv)>3 else 0
root=Path('job');here=Path.cwd()
target=root/f'out-{mode}-{lo:03}-{n:03}.tar.gz'
def read(p):return json.loads(p.read_text())
assert mode in ('tables','models','sample','trace','full')
seen=set()
with tarfile.open(target.with_suffix('.tmp'),'w:gz',compresslevel=2) as t:
 def add(p,d=None,check=None):
    p=Path(p);d=d or p
    if str(d) in seen:return
    assert not Path(d).is_absolute() and '..' not in Path(d).parts
    if check:assert sha(p)==check,p
    assert p.is_file() and not p.is_symlink(),p
    t.add(str(p),arcname=str(d),recursive=False);seen.add(str(d))
 if mode=='tables':
    for pat in ('*.sh','*.py','config.json','ref/**/*.py','ref/**/*.json'):
        for p in here.glob(pat):add(p,Path('src')/p.relative_to(here))
    for pat in ('init/*.*','*.json','progress.md','logs/*','final/*','[AB]/*.json','[AB]/process','proof/*.*'):
        for p in root.glob(pat):
            if p.suffix not in ('.pt','.tmp','.lock') and p.is_file():add(p)
    info=read(root/'A/code.json')
    files=dict(info['modules'])
    files.update(read(root/'init/ready.json')['precision']['sources'])
    for i,(s,h) in enumerate(files.items()):
        p=Path(s)
        if p.suffix=='.py' and 'cache' not in p.parts and not p.is_relative_to(here):
            add(p,Path('sources')/f'{i:03}_{p.name}',h)
 elif mode=='models' and lo==0:
    for p in (root/'init').glob('*.pt'):add(p)
 for k in 'AB':
    for r in range(lo,n+1):
        d=root/k/f'{r:03d}';a=read(d/'done.json')
        if mode=='tables':
            add(d/'done.json')
            for p in d.iterdir():
                if p.suffix in ('.csv','.json'):add(p,check=a['hashes'].get(p.name))
        else:
            for p,h in a['hashes'].items():
                if mode=='full' and p.endswith(('.pt','.npz')) or mode=='trace' and p=='trajectories.npz' or mode=='sample' and r>0 and p=='trajectories.npz' or mode=='models' and (p=='actor.pt' or p=='state.pt' and (r%16==0 or r==1)):
                    add(d/p,check=h)
target.with_suffix('.tmp').replace(target)
print(target,len(seen),target.stat().st_size,sha(target))