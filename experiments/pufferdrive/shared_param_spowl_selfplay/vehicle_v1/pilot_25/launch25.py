"""Exclusive P25 branch owner. Lock code on admission and continue only matching full state."""
from base25 import *
import subprocess,shutil,time
mutex=lock('formal')
assert WORK==ARM and ARM in ('P25A','P25B')
os.chdir(root)
assert rd(HOME/'evidence/qualification.json')['factor']==1
assert rd('evidence/gpu.json')['actor']
assert rd(HOME/'evidence/index_verified.json')['count']==3979
for row in (HOME/'evidence/common.sha').read_text().splitlines():
 val,f=row.split();assert sha(Path('fast/pairs')/f)==val
assert sha('pilot_01/train.py')==sha(HOME/'train25.py')
files=[HOME/n for n in ['base25.py','aux25.py','train25.py','worker25.py','sim25.py','worker22.py','policy_rule.py','rule25.py','audit20.py','proof.py','cmd25.sh','rolling.py','preregistration.json','collect17.py','evidence/qualification.json','evidence/common.sha','launch25.py']]+list(Path('pilot_01').glob('*.py'))+[Path('pilot_01/configs/experiment.json'),Path('rosters/legal.json')]
spec=dict(run=RUN,arm=ARM,mode='D',start=100000,factor=1,files={str(f):sha(f) for f in files})
if Path('evidence/formal_lock.json').exists():assert rd('evidence/formal_lock.json')==spec
else:write('evidence/formal_lock.json',spec)
def last():
 if not Path('fast/checkpoints/resume.pt').exists():
    assert not Path('evidence/latest.json').exists()
    return 100000
 s=get('fast/checkpoints/resume.pt');k=s['gradient_updates']
 assert s['arm25']==ARM and s['run_id']==RUN and rd('evidence/latest.json')['step']==k
 assert s['extra20']['k']==k and s['extra20']['count']['seq_slots']==(k-100000)//16
 assert k%16==0 and k<=140000
 return k
while True:
 k=last()
 if k==140000 or Path('evidence/stop.json').exists():break
 assert not Path('evidence/final_lock.json').exists() and shutil.disk_usage('fast').free>80*2**30
 write('logs/owner.json',dict(pid=os.getpid(),k=k,run=RUN,time=time.time()))
 print('START',k,time.ctime())
 subprocess.run(['bash','cmd25.sh',ARM,ARM+'/pilot_01/train.py','--group','D','--until','140000'],cwd=HOME,check=True)
 end=last()
 if end==100016 and k==100000:continue
 print('EXIT_BOUNDARY',end,time.ctime());break
