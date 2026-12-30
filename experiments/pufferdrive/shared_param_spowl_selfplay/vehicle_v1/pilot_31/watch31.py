"""Detached lightweight status export. Never controls the training or evaluation loops."""
from pulse31 import *
import fcntl
from allcar31 import report
def atom(p,z):
    f=p.with_suffix('.part')
    f.write_text(json.dumps(z,indent=2))
    f.replace(p)
root=Path('job')
gate=(root/'watch.lock').open('w')
fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
prev=None
while True:
    try:
        s=status()
        s['gpu']=subprocess.getoutput('nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader')
        atom(root/'current.json',s)
        view={'when':s['when'],'gpu':s['gpu'],'free_GB':s['free_GB'],'serial':s['serial'],'evaluating':s['evaluating']}
        for a in 'DB':
            view[a]={k:s[a].get(k) for k in ('k','ck','stage','alive','age','sps','recent_sps','evals','final')}
        print(json.dumps(view),flush=True)
        pair=(s['D']['evals'],s['B']['evals'])
        if prev!=pair:
            atom(root/'comparison.json',report('eval_all'))
            prev=pair
        if (root/'STOP').exists() or any(s[a]['stop'] for a in 'DB') or all(s[a]['final'] and s[a]['eval_status']=='complete' for a in 'DB'):break
    except Exception as e:
        print(time.ctime(),type(e).__name__,str(e),flush=True)
    time.sleep(120)
