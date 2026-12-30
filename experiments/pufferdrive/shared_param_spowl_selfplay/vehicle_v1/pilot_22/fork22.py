"""Only a read-only 100k parent is eligible for a mid-stage fork."""
from pathlib import Path
import json,sys,shutil,os
root=Path(__file__).resolve().parent
old=root.parent/'pilot_20'/'D'
arm=sys.argv[1]
assert arm in ('Old','U','E','UE','F','Split','Twin','Fcheck','Ucheck','Echeck')
dst=root/arm;bulk=root/'bulk'/arm
dst.mkdir(exist_ok=True)
def private(p):
 d=bulk/p;d.mkdir(parents=True,exist_ok=True)
 if not (dst/p).exists():(dst/p).symlink_to(d)
 assert os.path.samefile(dst/p,d)
for p in ['cache','data','pilot_01/D/checkpoints','pilot_01/D/logs','pilot_01/common/checkpoints','pilot_01/common/logs']:
 (dst/p).parent.mkdir(exist_ok=True,parents=True);private(p)
for stage in ['pilot_01','pilot_02_mppi','pilot_03_actor','pilot_04_collection','pilot_05_ego']:
 d=dst/stage
 for sub in ['configs','train_configs','logs']:(d/sub).mkdir(exist_ok=True,parents=True)
 for f in (old/stage).glob('*.py'):
  s=f.read_text()
  if f.name=='train.py':
   s=s.replace('from extra20 import Extra','from pilot22 import Extra')
   s=s.replace("            assert updates == vstep*env.size-warmup == int(agent.model.actor_update_count)","            assert updates == vstep*env.size-warmup == int(agent.model.actor_update_count)")
   s=s.replace('                if updates%5000==0:',"""                if updates in (109000,119000,129000,139000):
                    save_model()
                if updates%5000==0:""")
   s=s.replace('                save_full()\n                if signals','''                save_full()
                if updates in (120000,140000):link_once(resume,ck/f'resume-{updates:08d}.pt')
                if signals''')
   s=s.replace('            if periodic or signals["save"] or updates == target:',"""            if periodic or signals["save"] or updates == target:""")
   s=s.replace('        target = budget', '        target = budget')
   s=s.replace('    spec = route_spec(route)','    assert route=="D" and until in (100016,100032,120000,140000)\n    spec = route_spec(route)')
   if arm in ('Old','Fcheck','Ucheck','Echeck'):
    s=s.replace('                extra.after(updates,stats)','                extra.after(updates,stats)\\n                return'.replace('\\n','\n'))
  out=d/f.name
  if out.exists():assert out.read_text()==s
  else:out.write_text(s)
for p in ['pilot_01/configs/experiment.json','pilot_01/configs/entropy.json','pilot_02_mppi/configs/search.json','pilot_01/common/logs/complete.json']:
 if not (dst/p).exists():shutil.copyfile(old/p,dst/p)
p='pilot_01/common/checkpoints/resume-00100000.pt'
if not (dst/p).exists():(dst/p).symlink_to(old/p)
assert os.path.samefile(old/p,dst/p)
(dst/'data/events.jsonl').touch(exist_ok=True)
print('fork',arm,(dst/p).resolve())
