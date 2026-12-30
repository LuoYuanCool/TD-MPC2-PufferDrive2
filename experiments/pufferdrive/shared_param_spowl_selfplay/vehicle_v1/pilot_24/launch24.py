"""Single-owner training process. Only a committed, intact Pilot24 boundary may resume."""
import subprocess,os,time,sys,shutil
from control24 import *
mutex=lock('formal')
tests()
assert not Path('evidence/stop.json').exists()
assert not Path('evidence/final_lock.json').exists()
for f in ['gpu','cpu','probe_data','probe_eval','source100','control']:assert Path('evidence/'+f+'.json').exists()
assert sha('train24.py')==sha('P24C/pilot_01/train.py')
assert rd('evidence/gpu.json')['zero_match']
assert sha('bulk/history/100000.pt')==rd('preregistration.json')['original'].splitlines()[2].split()[0]
assert sha('fast/archive99.pt')==rd('preregistration.json')['original'].splitlines()[1].split()[0]
inputs=['launch24.py','train24.py','P24C/pilot_01/train.py','P24C/pilot_01/pilot_model.py','P24C/pilot_01/configs/experiment.json','aux24.py','plan24.py','command24.sh','run.sh','cmd.sh','readme24.json','preregistration.json','rolling.py','proof.py','worker24.py','worker22.py','audit20.py','fast/pairs/100000.done.json','evidence/gpu.json','evidence/refresh_lock.json','evidence/fast.sha','fast/Fpre.pt']
freeze('formal',inputs)
assert sha('fast/parent/resume-00100000.pt')==rd('preregistration.json')['original'].splitlines()[0].split()[0]
def last():
    f=Path('fast/checkpoints/resume.pt')
    if not f.exists():
        assert not Path('evidence/latest.json').exists()
        return 100000
    v=get(f);k=v['gradient_updates']
    assert v['arm24']=='P24C' and v['run_id']==RUN and k==rd('evidence/latest.json')['step']
    assert v['extra20']['k']==k and v['extra20']['count']['seq_slots']==(k-100000)//16
    return k
while True:
    k=last()
    assert can_start(False,k,True,False)
    assert shutil.disk_usage('.').free>16*2**30
    print('START',k,time.ctime(),flush=True)
    write('logs/owner.json',dict(pid=os.getpid(),start=k,run=RUN,time=time.time()))
    subprocess.run(['env','MODE=D','bash','cmd.sh','P24C','P24C/pilot_01/train.py','--group','D','--until','140000'],check=True)
    end=last()
    if end==100016 and k==100000:continue
    print('EXIT_BOUNDARY',end,time.ctime(),flush=True)
    break
