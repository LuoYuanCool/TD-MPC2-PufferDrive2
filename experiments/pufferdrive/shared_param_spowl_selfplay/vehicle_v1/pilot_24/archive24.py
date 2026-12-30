"""Read-only export, with training records delimited by the last complete cycle."""
from pathlib import Path
from prepare24 import *
from control24 import lock
import tarfile,sys,difflib,subprocess,platform
l=lock('export')
root=Path.cwd()
stage=rd('evidence/latest.json')['step']//1000*1000
final=stage==140000 and Path('evidence/finish_eval.json').exists() and Path('evidence/validity.json').exists()
if 'final' in sys.argv:assert final
if final:
    assert rd('evidence/validity.json')['valid']
    assert not rd('evidence/stop_review.json')['stop']
    assert rd('evidence/latest.json')['rank']==640
    assert rd('evidence/latest.json')['slots']==2500
    assert rd('evidence/latest.json')['effective']==rd('evidence/validity.json')['effective']
    assert rd('evidence/latest.json')['actions']==rd('evidence/validity.json')['action']
f=Path('export24');f.mkdir(exist_ok=True)
if not (f/'F_cost.json').exists():
    base=[]
    for k in range(100000,120000,1000):
        a='F' if k>100000 else 'Common'
        q=rd(f'../pilot_22/bulk/{a}/pairs/{k}.json')
        base.append({key:q[key] for key in ['k','runs','steps','extra','seconds']})
    v=rd('../pilot_22/F/pilot_01/D/logs/last_boundary.json')
    write(f/'F_cost.json',dict(cycles=base,last=v))
versions=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,path=str(root),device=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv']).decode(),stage=stage,complete=final)
write(f/'system.json',versions)
diffs=[]
for a,b in [('evidence/source/train.py','P24C/pilot_01/train.py'),('extra20.py','aux24.py')]:
    diffs.extend(difflib.unified_diff(Path(a).read_text().splitlines(True),Path(b).read_text().splitlines(True),fromfile=a,tofile=b))
(f/'changes.diff').write_text(''.join(diffs))
if final:
    def hashfile(fn):
        h=hashlib.sha256()
        with open(fn,'rb') as fi:
            for buf in iter(lambda:fi.read(8388608),b''):h.update(buf)
        return h.hexdigest()
    big={}
    for p in sorted([*Path('fast/checkpoints').glob('resume-*.pt'),*Path('fast/online').glob('*.pt'),*Path('fast/probe').glob('*/[25]*.pt'),*Path('fast/ref').glob('*.pt')]):
        obj=get(p)
        rec=dict(size=p.stat().st_size,sha=hashfile(p))
        if p.name.startswith('resume-'):
            k=int(p.stem.split('-')[1]);assert obj['gradient_updates']==k
            assert obj['extra20']['k']==k and obj['learner']['imagination_rng'].numel()>0
            assert obj['extra20']['count']['seq_slots']==(k-100000)//16
            from plan24 import digest,policy_state
            policy=digest(policy_state(obj['model'],True))
            assert policy==rd(f'fast/checkpoints/{k}.json')['policy']
            if (k%1000)==0:assert policy==get(f'fast/online/{k}.pt')['sha']
            ref=obj['replay'].get('anchor')
            if ref:
                src=get(ref[0]);assert 'anchor' not in src['replay'] and src['replay']['total_rows']==ref[1]
            rec.update(k=k,anchor=ref,version=policy,rows=obj['replay']['total_rows'],actual=obj['extra20']['count']['seq_effect'],extra_packet=obj['extra20']['packet'])
        big[str(p)]=rec
    assert len([k for k in big if k.startswith('fast/checkpoints/')])==8
    write(f/'weights.json',big)
def group(pattern):
    return [v for v in Path('.').glob(pattern) if v.is_file() and not v.name.endswith(('.tmp','.lock'))]
files=[]
for g in ('*.py','*.sh','*.json','evidence/**/*','P24C/pilot*/*.py','P24C/pilot*/configs/*.json','P24C/pilot_01/D/configs/*.json','P24C/pilot_01/D/logs/*','P24C/data/*','fast/probe/*/done.json','fast/checkpoints/[0-9]*.json','fast/probe/batches.csv','fast/pairs/*.json','fast/pairs/*.csv','tables/**/*','rosters/*','counts/**/*','comparisons/**/*','logs/*','export24/*'):
    files+=group(g)
assert len(files)==len(set(files))
with tarfile.open('export.tmp','w:gz',compresslevel=3) as archive:
    for src in sorted(files):
        if src.parent==Path('fast/pairs') and int(src.name.split('.')[0])>=stage:continue
        if src.parent==Path('P24C/data') and src.name[0].isdigit() and int(src.stem)>=stage:continue
        archive.add(src,arcname=str(src),recursive=False)
Path('export.tmp').replace('result24.tar.gz')
print('EXPORT',stage,final,len(files),sha('result24.tar.gz'))
