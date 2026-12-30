from pathlib import Path
import time,os,sys,json,fcntl
from audit22 import save
pid=int(sys.argv[1])
lock=open('logs/watch.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
start=Path('/proc',str(pid),'stat')
key=start.read_text().split()[21]
while start.exists() and start.read_text().split()[21]==key:
 d={}
 for a in ('U','F','E','UE'):
  b=Path(a)/'pilot_01/D/logs/last_boundary.json';st=Path(a)/'data/steps.bin'
  d[a]=dict(full=json.loads(b.read_text())['step'] if b.exists() else 100000,observed=100000+(st.stat().st_size//32 if st.exists() else 0))
 v=dict(t=time.time(),pid=pid,arms=d,phase=Path('logs/phase').read_text().strip() if Path('logs/phase').exists() else 'pre')
 save('logs/heartbeat.json',v);print(json.dumps(v),flush=True)
 time.sleep(30)
