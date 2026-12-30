from pathlib import Path
import fcntl,json,time,subprocess,datetime,shutil
from locate import root
lock=open(root/'logs/watch.lock','w')
fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
def last(p):
    if not p.exists() or not p.stat().st_size:return {}
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-100000))
        for s in reversed(f.read().splitlines()):
            try:return json.loads(s)
            except ValueError:pass
    return {}
def sample():
    data=dict(date=datetime.datetime.now().isoformat(),time=time.time(),
        gpu=subprocess.getoutput('nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits'),
        free=[shutil.disk_usage(root/d).free for d in ['.','bulk']])
    data['phase']=(root/'logs/phase').read_text().strip() if (root/'logs/phase').exists() else 'preflight'
    data['compute']=subprocess.getoutput('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits')
    for a in ['Off','testA','testB','testD','A','B','C','D']:
        paths=list((root/a).glob('pilot_*/*/logs/last_boundary.json'))
        if not paths:continue
        p=max(paths,key=lambda p:p.stat().st_mtime)
        d=p.parent
        u=last(root/a/'data/events.jsonl')
        m=last(d/'training.jsonl')
        b=json.loads(p.read_text())
        k=b.get('step',b.get('updates',0))
        step=max(k,u.get('step',0),m.get('gradient_updates',0))
        if a not in st or step<st[a][0]:st[a]=step,time.time()
        k0,t0=st[a]
        rate=(step-k0)/max(time.time()-t0,.1)
        target=50000
        if (root/'selection.json').exists() and a in json.loads((root/'selection.json').read_text())['full']:target=350000
        data[a]=dict(stage=d.parent.name,update=step,boundary=k,age=time.time()-p.stat().st_mtime,
            impact=u.get('impact'),rank=u.get('ratio'),keep=u.get('keep_n'),base=u.get('base'),
            train=m.get('train_seconds'),rate=rate,eta=(target-step)/rate if rate>0 and step<target else None)
    print(json.dumps(data),flush=True)
    tmp=root/'logs/monitor.tmp'
    tmp.write_text(json.dumps(data));tmp.replace(root/'logs/monitor.json')
st={}
while not any((root/'logs'/x).exists() for x in ['stop.watch','results.ok']):
    try:sample()
    except Exception as e:print(type(e),str(e),file=__import__('sys').stderr)
    time.sleep(60)
