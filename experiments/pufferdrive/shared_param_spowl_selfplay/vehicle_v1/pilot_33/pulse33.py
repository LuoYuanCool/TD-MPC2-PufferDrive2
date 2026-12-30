"""External read-only status from committed points and live writer."""
import json,time,os,shutil,subprocess
from pathlib import Path
j=Path(__file__).resolve().parent/'job'
def read(f):
 p=j/f
 return json.loads(p.read_text()) if p.is_file() else {}
def tail(f):
 p=j/f
 if not p.is_file() or not p.stat().st_size:return {}
 with p.open('rb') as a:
    a.seek(max(0,p.stat().st_size-10000))
    for s in reversed(a.readlines()):
        try:return json.loads(s)
        except ValueError:pass
 return {}
def check():
 tr=read('train.json');ev=read('eval.json');ck=read('ck/latest.json');p=tr.get('pid',0)
 def active(p):
    try:return '33.py' in Path('/proc/'+str(p)+'/cmdline').read_text()
    except OSError:return False
 r=tail('logs/summary.jsonl');v=tail('logs/steps.jsonl')
 f=sorted((j/'eval_all').glob('*.json'),key=lambda p:int(p.stem))
 last=read(f[-1]) if f else {}
 stamp=tr.get('when',0)
 gpu=subprocess.getoutput('nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits')
 return dict(time=time.strftime('%Y-%m-%d %T'),active=active(p),pid=p,k=max(v.get('step',0),tr.get('k',0)),stage=tr.get('stage','preflight'),age=int(time.time()-stamp),sps=tr.get('sps'),eta_h=tr.get('eta_h'),gpu=gpu,stopped=(j/'STOP').exists(),free=round(shutil.disk_usage(j).free/1e9),ck=ck.get('k'),
     batch=ck.get('cursor'),ev=(ev.get('stage'),ev.get('k'),len(f)),last=last,steps=tr.get('totals'),summary=r,warn=tail('logs/warnings.jsonl'))
if __name__=='__main__':print(json.dumps(check()))
