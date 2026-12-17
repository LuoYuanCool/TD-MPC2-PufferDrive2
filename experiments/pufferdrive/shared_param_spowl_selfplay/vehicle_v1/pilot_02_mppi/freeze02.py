from eval02 import *
import subprocess
repo=Path('/home/liangshuang/TD-MPC2-PufferDrive2-phys-bptt')
src='/home/liangshuang/tdmpc2'
def git(p,*a):return subprocess.check_output(['git','--no-optional-locks','-C',p,*a])
def ref(p):return git(p,'rev-parse','HEAD').decode().strip()
def status(p,scope):return git(p,'status','--short','--branch','--untracked-files=normal','--',scope).decode()
commit='be1fb219b695489ad465c90409eeeae8dac22d11'
scope=P1.relative_to(src)
comp={str(p.relative_to(src)):p.read_bytes()==git(repo,'show',commit+':'+str(p.relative_to(src))) for p in (P1/'train.py',P1/'evaluate.py',P1/'pilot_model.py',P1/'configs/experiment.json')}
assert all(comp.values())
data=dict(reference=commit,publication=ref(repo),training=ref(src),publication_status=status(repo,str(scope)),training_status=status(src,str(scope)),
    equal=comp,files=files(),paths=paths(),spec=CFG,
    hashes={str(p):digest(p) for p in [P1/'train.py',*(checkpoint(k,300000) for k in ['D','B','Dplus']),
        *(checkpoint(k,u) for k in ['B','D'] for u in (280000,290000)),*(VEHICLE/'manifests'/(s+'.json') for s in orig.COHORTS)]})
out=ROOT/'configs/frozen.json'
if out.exists() and json.loads(out.read_text())==data:pass
else:atomic_write_json(out,data)
print(comp,data['training_status'])
