from audit22 import *
import tarfile,subprocess
arms=['U','F','E']+(['UE'] if Path('UE/data/100000.json').exists() else [])
assert Path('stage1_gate.json').exists()
known={}
for l in Path('evidence/objects.jsonl').read_text().splitlines():
 r=json.loads(l);known[tuple(r['key'])]=r['sha']
paths=[];big=[]
for pat in ('*.py','*.sh','*.json','*.sha','logs/*','evidence/**/*','rosters/*','eval/rosters/*','scores/**/*','tables/*','diag/**/*','dev/D20/*.csv','bulk/newprobe/**/*.json','bulk/Common/pairs/*.json','bulk/D20/pairs/*.json'):
 paths+=list(Path('.').glob(pat))
for a in arms+['Old','Ucheck','Fcheck','Echeck','Twin','Split']:
 for pat in ['data/*.json*','data/steps.bin','data/steps.rollback*','pilot_01/D/checkpoints/*.json','pilot_01/*.py','pilot_01/configs/*.json','pilot_01/D/logs/*.json*','pilot_01/D/configs/*.json','pilot_02_mppi/*.py','pilot_02_mppi/configs/*.json']:
  paths+=list(Path(a).glob(pat))
 paths+=list(Path('bulk',a,'pairs').glob('*.json'))
for p in [*Path('bulk').rglob('*.pt'),*Path('fast').rglob('*.pt'),Path('evidence/compareFail.pt'),*Path('.').glob('*/current.pt'),Path('heldout/diagnostic/50000.pt'),Path('F/pilot_01/common/checkpoints/resume-00100000.pt'),*[Path('../pilot_20/D/pilot_01')/('common' if i<=100000 else 'D')/'checkpoints'/f'step-{i:08d}.pt' for i in range(80000,120001,10000)]]:
 if not p.is_file() or p.name.startswith('.'):continue
 s=p.stat();k=(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
 h=known.get(k)
 if p.name=='resume-00100000.pt':h=J('evidence/baseline.json')['parent_sha256']
 if not h:h=H(p)
 known[k]=h
 big.append(dict(file=str(p),path=str(p.resolve()),size=s.st_size,sha256=h,links=s.st_nlink))
tab('evidence/objects.csv',big);paths.append(Path('evidence/objects.csv'))
with open('evidence/comparison.patch','wb') as f:
 for ln,rn in [('worker.py','worker22.py'),('../pilot_20/rolling.py','rolling.py'),('../pilot_20/D/pilot_01/train.py','U/pilot_01/train.py'),('/dev/null','pilot22.py')]:
  q=subprocess.run(['diff','-u',ln,rn],stdout=f);assert q.returncode in (0,1)
paths.append(Path('evidence/comparison.patch'))
paths=sorted(set(p for p in paths if p.is_file() and p.suffix not in ['.tmp','.pt','.lock']))
with open('SHA256SUMS','w') as f:
 for p in paths:f.write(H(p)+'  '+str(p)+'\n')
with tarfile.open('records22.tar.gz','w:gz',compresslevel=4,dereference=True) as tar:
 for p in paths+[Path('SHA256SUMS')]:tar.add(p,arcname=str(p),recursive=False)
print('ARCHIVE',len(paths),len(big),H('records22.tar.gz'))
