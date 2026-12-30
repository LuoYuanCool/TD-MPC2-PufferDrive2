"""Low frequency external observation. Never launches, signals or modifies a trainer."""
import time,fcntl,os,json
from pulse33 import check,j
fd=(j/'watch.lock').open('a+')
fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
last=-1
while not (j/'STOP').exists():
    try:
        z=check()
        u=z.pop('summary');v=z.pop('last')
        z.update(evaluated=v.get('k'),ok=v.get('success'))
        if u and u['k']!=last:
            last=u['k']
            z.update(coverage={k:v for k,v in u.items() if k.endswith('_steps')})
        if not z['active'] and z['stage']!='trained' or z['age']>600 and z['stage']!='trained':z['attention']=True
        print(json.dumps(z),flush=True)
        if z['stage']=='trained' and z['ev'][0]=='complete':break
    except Exception as exc:print(time.ctime(),str(exc),flush=True)
    time.sleep(90)
