from pathlib import Path
import os,json,time,sys,subprocess
def rd(f):return json.loads(Path(f).read_text())
def latest(f):
 with open(f,'rb') as g:
    g.seek(max(0,os.fstat(g.fileno()).st_size-32768))
    for line in reversed(g.readlines()):
        try:return json.loads(line)
        except:pass
 return {}
def summary(w):
 d=Path(w);h=rd(d/'heartbeat.json');a=rd(d/'evidence/latest.json')
 ck=int(a['step']);k=latest(d/'data/events.jsonl').get('step',h['step'])
 age=time.time()-h['time'];live=Path('/proc/'+str(h['pid'])).exists()
 j=max([int(f.stem) for f in (d/'audit').glob('1*.json') if f.stem.isdigit()])
 z=rd(d/f'audit/{j}.json')
 ev={};cycles={}
 for folder in ['dev','diagnostic','confirm']:
    for f in sorted((d/'counts'/folder/w).glob('1*.json')):
        if not f.stem.isdigit():continue
        r=rd(f);x=r['y']
        ev[folder+'-'+f.stem]=[x[0],x[1]+x[2],x[3]]
 for f in sorted((d/'audit').glob('1*000.json')):
    q=rd(f);c=q['cnt']
    f=d/'fast/pairs'/f"{q['k']-1000}.done.json"
    info=rd(f) if not (Path('json_cache')/f).exists() else rd(Path('json_cache')/f)
    cycles[str(q['k'])]=[c[t] for t in ['slot','aux_dp','aux_da','guard','submit_dp','assist_maps']]+[info['new'],info['recover'],info['queries']]
 logs={p:(d/f'logs/{p}.log').read_text().splitlines()[-1][:160] for p in ['run','monitor','follow','eval']}
 broken=[l for l,v in logs.items() if 'Error' in v or 'Traceback' in v or 'assert ' in v]
 if ((not live or age>180) and ck!=140000) or (k-j>1300):broken.append('status')
 if j>=104000:
    dt=z['clock']-rd(d/f'audit/{j-3000}.json')['clock']
    eta=(140000-k)*dt/3000
 else:eta=h['eta']
 return dict(step=k,boundary=ck,live=live,age=round(age),eta=round(eta/60),last=j,slots=h['slots'],eff=h['effective'],act=h['actions'],wall=round(h['seconds']),results=ev,cycles=cycles,warnings=broken,logs=logs,follow=max([int(p.stem) for p in (d/'tables/follow').glob('*.json')] or [0]))
data={w:summary(w) for w in ('P25A','P25B')}
data['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
data['time']=time.strftime('%F %T')
print(json.dumps(data))
