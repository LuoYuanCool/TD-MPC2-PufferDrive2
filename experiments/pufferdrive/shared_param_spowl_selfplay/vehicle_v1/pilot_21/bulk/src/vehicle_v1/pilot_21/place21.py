"""Byte-identical storage relocation, only at a full boundary with no active rolling link."""
import time,os,shutil,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
ssd=Path('/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/pilot_21/nvme21')
fast=ssd/'fast'
fast.mkdir(parents=True,exist_ok=True)
p=R/'rolling.py'
locked=json.loads((R/'preregistration.json').read_text())['files']['rolling.py']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(p)==locked
copy=ssd/'rolling.py'
if not copy.exists():shutil.copyfile(p,copy)
assert sha(copy)==locked
if p.is_symlink():assert p.resolve()==copy;quit()
temp=R/'.nvme21.py'
if not temp.is_symlink():temp.symlink_to(copy)
assert temp.resolve()==copy and sha(temp)==locked
print('staged',copy,locked)
ck=R/'D/pilot_01/D/checkpoints/resume.pt'
while (R/'logs/phase').read_text().strip()=='D.120000':
 b=json.loads((R/'D/pilot_01/D/logs/last_boundary.json').read_text())
 if b['step'] in (110000,120000) and not ck.is_symlink() and ck.is_file() and shutil.disk_usage(ssd).free>32*2**30:
    assert not (R/'A/pilot_01/D/checkpoints/resume.pt').exists()
    assert sha(p)==locked
    os.link(p,R/'evidence/rolling_original.py')
    if ck.is_symlink():raise SystemExit('hold')
    temp.replace(p)
    assert sha(p)==locked and p.resolve()==copy
    proof=dict(when=time.strftime('%F %T'),step=b['step'],pre=locked,post=sha(p),target=str(copy),free=shutil.disk_usage(ssd).free)
    (R/'evidence/storage.json').write_text(json.dumps(proof));print(proof)
    break
 time.sleep(5)
