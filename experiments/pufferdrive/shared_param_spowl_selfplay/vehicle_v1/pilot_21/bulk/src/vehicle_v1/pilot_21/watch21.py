import json,os,subprocess,time,shutil,fcntl
from pathlib import Path
root=Path(__file__).resolve().parent
logs=root/'logs'
lock=(logs/'watch.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def tail(p):
 if not p.is_file() or not p.stat().st_size:return {}
 with p.open('rb') as f:
  f.seek(max(0,p.stat().st_size-200000))
  return json.loads(f.read().splitlines()[-1])
while not (logs/'stop').exists():
 try:
  phase=(logs/'phase').read_text().strip()
  gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
  d=dict(date=time.strftime('%F %T'),phase=phase,gpu=gpu,disk=[shutil.disk_usage(f).free for f in [root,root/'fast']])
  for a in ['A','D']:
   f=root/a/'data/events.jsonl';b=root/a/'pilot_01/D/logs/last_boundary.json'
   d[a]=dict(step=tail(f).get('step'),age=int(time.time()-f.stat().st_mtime),boundary=json.loads(b.read_text())['step'] if b.exists() else None)
  print(json.dumps(d),flush=True)
  t=logs/'pulse.tmp';t.write_text(json.dumps(d));t.replace(logs/'pulse.json')
  if phase=='stage1_analysis':break
 except Exception as e:print(repr(e),flush=True)
 time.sleep(45)
