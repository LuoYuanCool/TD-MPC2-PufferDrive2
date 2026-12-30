"""Lightweight read-only audit for this run. Never feeds scores into the learner."""
import time,os,json,fcntl,sys
from pathlib import Path
from collections import Counter
J=Path(__file__).absolute().parent/'job'
def read(x):
    return json.loads(x.read_text()) if x.exists() else {}
def running(p):
    try:os.kill(int(p),0);return True
    except (OSError,ValueError):return False
def report():
    f=(J/'logs/steps.jsonl').open()
    n=0;count=Counter();latest={};shadow={};v=0;window=Counter()
    while True:
        while True:
            mark=f.tell();line=f.readline()
            if not line.endswith('\n'):
                f.seek(mark);break
            r=json.loads(line)
            if r['s']!=n+1:count['nonconsecutive']+=1
            n=r['s']
            for k in ('terminal_event','pair','N_h','R_h','path_h','K_h','local_h','world_value_effect','wm_action_grad','rank','mc','path_effect','K_effect','N_effect','R_effect'):
                if r.get(k,0)>0:count[k]+=1;window[k]+=1
            if 'shadow_error' in r:shadow=r;count['audits']+=1;window['audits']+=1
            latest=r
            if n%1000==0:
                dest=J/f'proof/range_{n}.json';dest.write_text(json.dumps(dict(begin=n-999,end=n,active=window)))
                window=Counter()
        dev={};results=read(J/'result.json')
        for file in sorted((J/'eval').glob('dev_*.json')):
            obj=read(file);dev[obj['k']]=obj['counts']
        p=(J/'proc').read_text().split()[0]
        q=(J/'evalpid').read_text().strip()
        data=dict(time=time.ctime(),update=n,train_pid=p,alive=running(p),eval_alive=running(q),
            latest_save=read(J/'state/latest.json'),active=count,dev=dev,health=read(J/'heartbeat.json'),last=latest,shadow=shadow,final=results)
        path=J/'progress.tmp';path.write_text(json.dumps(data,indent=2));os.replace(path,J/'progress.json')
        if not v or n//1000!=v//1000:print(time.ctime(),n,dev,count,flush=True)
        v=n
        if results or (J/'STOP').exists() or '--once' in sys.argv:break
        if not data['alive'] and not (J/'proof/final.json').exists():break
        time.sleep(20)
if __name__=='__main__':
    lock=(J/'audit.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);report()
