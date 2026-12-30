from base25 import *
import shutil,time
from rolling import expand
os.chdir(root);lk=lock('formal')
f=Path('fast/checkpoints/resume.pt')
assert f.resolve()==Path('fast/checkpoints/roll/rolling.pt').resolve()
obj=get(f);k=obj['gradient_updates'];assert k==102000 and obj['run_id']==RUN
v=rd('evidence/latest.json')
assert v['step']==101008 and obj['arm25']==ARM
assert digest(policy_state(obj['model']))==get('fast/online/102000.pt')['sha']
assert all(int(s['step'])==k for s in obj['policy_optimizer']['state'].values())
assert obj['extra20']['k']==obj['readout']['updates']==obj['pid_totals']['n']==k
assert obj['extra20']['bytes']==Path('data/events.jsonl').stat().st_size
assert len(open('data/events.jsonl').readlines())==2000
for key,value in obj['offsets'].items():assert Path(f'pilot_01/D/logs/{key}.jsonl').stat().st_size==value
rr=expand(obj['replay'])
assert all(len(x)==min(rr['capacity'],rr['total_rows']) for x in rr['fields'].values())
dst=Path('fast/checkpoints/resume-00102000.pt')
if not dst.exists():os.link(f.resolve(),dst)
assert f.samefile(dst)
for name in ('formal_lock','latest'):
 shutil.copyfile(f'evidence/{name}.json',f'evidence/{name}.before102.json')
t=f.stat().st_mtime
c=obj['extra20']['count'];v.update(step=k,slots=c['seq_slots'],effective=c['seq_effect'],actions=c['seq_action'],rank=c['ranking']-1600,time=t,policy=digest(policy_state(obj['model'])))
write('evidence/latest.json',v);write('fast/checkpoints/102000.json',v)
spec=rd('evidence/formal_lock.json')
assert spec['files'][str(HOME/'rolling.py')]==sha(HOME/'evidence/repair/rolling_pre.py')
spec['files'][str(HOME/'rolling.py')]=sha(HOME/'rolling.py')
write('evidence/formal_lock.json',spec)
write('evidence/repair102.json',dict(checkpoint=sha(f),step=k,rows=rr['total_rows'],verified=v,seconds_since_save=time.time()-t,offsets=obj['offsets'],reason='resolve private mount path on both sides'))
print('102K_RECOVERED',ARM,v)
