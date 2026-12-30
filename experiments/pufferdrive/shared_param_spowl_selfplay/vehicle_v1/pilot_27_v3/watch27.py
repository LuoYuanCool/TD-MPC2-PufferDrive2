import json,os,time,sys,subprocess,shutil,fcntl
from pathlib import Path
from collections import Counter
D=Path('job')
def read(p):return json.loads(p.read_text())
def write(p,z):
 x=p.with_suffix('.tmp');x.write_text(json.dumps(z,ensure_ascii=False));x.replace(p)
def summary(k):
 root=D/k;p,log=(root/'process').read_text().split();proc=Path('/proc')/p/'cmdline'
 try:active='train27.py' in proc.read_text()
 except OSError:active=False
 phase=read(root/'progress.json')
 done=sorted(root.glob('*/done.json'))
 dep=done[-1].parent;last=int(dep.name);warnings=[]
 out=dict(pid=p,active=active,last=last,phase=phase['stage'],age=int(time.time()-phase['at']),log=log,state=str(dep/'state.pt'))
 if last:
    q=read(dep/'round.json');a=read(dep/'done.json')
    assert a['version']==q['version'] and a['r']==q['r']==last and len(q['ids'])==128
    b=q['basis'];pr=q['selected'];c=q['candidates']
    if q['zeros']>=2:warnings.append('zero_update_chain')
    if not b['G']['nonzero'] or (q['world']['F'] and not b['model']['nonzero']):warnings.append('gradient')
    if last>=8 and not any(read(x.parent/'round.json')['selected']['pick'].startswith('GM') for x in done[-8:]):warnings.append('GM_unselected8')
    out.update(pick=pr['pick'],version=q['version'],cost=a['seconds'],eval=q['eval'],zeros=q['zeros'],ng=b['G']['nonzero'],nm=b['model']['nonzero'],rank=b['rankGM'],
        unique=len({c[n]['hash'] for n in ('G1','GM1','Gq','GMq','origin')}),sat=q['saturation'],reasons=[c[n]['reason'] for n in ('G1','GM1','Gq','GMq')],peak=q['peak'],calls=q['counts'])
 if not active and last<128:warnings.append('inactive')
 if out['age']>300 and last<128:warnings.append('stalled')
 out['warnings']=warnings;return out
def monitor():
 with (D/'watch.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (D/'logs/resource.jsonl').open('a',buffering=1) as f:
        while True:
            states=[summary(k) for k in 'AB']
            gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.free,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
            z={'at':time.time(),'date':time.ctime(),'arms':states,'gpu':gpu.stdout.strip(),'free':shutil.disk_usage(D).free,'load':os.getloadavg()}
            f.write(json.dumps(z)+'\n');write(D/'health.json',z)
            msg=['# Pilot27 v3 · '+time.ctime()]+[f"{k}   {x['last']}/128   PID {x['pid']}   {x['phase']}   {x['state']}   {x['warnings']}" for k,x in zip('AB',states)]
            p=D/'progress.tmp';p.write_text('\n\n'.join(msg));p.replace(D/'progress.md')
            if (D/'STOP').exists() or (D/'final/terminal.done').exists():return
            time.sleep(25)
if __name__=='__main__':monitor()
