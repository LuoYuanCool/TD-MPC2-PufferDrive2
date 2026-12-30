"""Generate private copies of the historical entry points, with no trained state."""
from pathlib import Path
import sys,shutil,os
root=Path(__file__).resolve().parent
prev=root.parent/'pilot_18'
def change(s,before,after):
    assert s.count(before)==1,before
    return s.replace(before,after)
arm=sys.argv[1]
dst=root/arm
dst.mkdir(exist_ok=True)
for stage in ['pilot_01','pilot_02_mppi','pilot_03_actor','pilot_04_collection','pilot_05_ego']:
    path=dst/stage
    for folder in ['logs','train_configs','configs']:
        (path/folder).mkdir(exist_ok=True,parents=True)
    for f in (prev/stage).glob('*.py'):
        s=f.read_text()
        if f.name=='pilot_model.py':
            s=change(s,'ROOT.parents[2]','ROOT.parents[3]')
        if f.name in ('train02.py','runtime05.py'):
            s=change(s,'ROOT.parent.parent','ROOT.parent.parent.parent')
        if f.name=='train.py':
            s=change(s,'            save_full()\n            clock=perf_counter()',"""            save_full()
            if os.environ['ARM']=='zero':return
            clock=perf_counter()""")

        if arm!='zero':
            from adapt import adapt
            s=adapt(f.name,s)
        (path/f.name).write_text(s)
for f in ['pilot_01/configs/entropy.json','pilot_01/configs/experiment.json','pilot_02_mppi/configs/search.json']:
    shutil.copy2(prev/f,dst/f)
for stage in ['pilot_01/common','pilot_01/D','pilot_02_mppi/T1','pilot_03_actor/R0','pilot_05_ego/R0-LR']:
    p=dst/stage
    p.mkdir(exist_ok=True)
    heavy=(root/'bulk'/arm/stage/'checkpoints').resolve()
    heavy.mkdir(parents=True,exist_ok=True)
    if not (p/'checkpoints').exists():(p/'checkpoints').symlink_to(heavy)
if len(sys.argv)>2:
    parent=sys.argv[2]
    assert parent!=arm
    src=root/parent/'pilot_01/common'
    d=dst/'pilot_01/common'
    if not (d/'checkpoints/resume.pt').exists():
        (d/'logs').mkdir(exist_ok=True)
        for f in (src/'logs').glob('*.jsonl'):shutil.copyfile(f,d/'logs'/f.name)
        for f in (src/'checkpoints').glob('step-*.pt'):os.link(f,d/'checkpoints'/f.name)
        os.link(src/'checkpoints/resume.pt',d/'checkpoints/resume.pt')
        (dst/'fork.txt').write_text(parent+'\n')
