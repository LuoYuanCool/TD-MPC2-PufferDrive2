"""Independent health monitor. This process never launches training or returns results to the policy."""
from pathlib import Path
import csv,os,time,fcntl,json,subprocess,shutil,sys
from collections import Counter
from clock30 import due
J=Path('job'); logs=J/'logs'
def get(p):
 return json.loads(p.read_text()) if p.is_file() else {}
def append(f,d):
 with (logs/f).open('a') as out:out.write(json.dumps(d,separators=(',',':'))+'\n')
def live(pid):
 f=Path('/proc')/str(pid)/'cmdline'
 return f.exists() and '30.py' in f.read_text()
def verify(ck):
    # Freeze BOTH csv files at the committed offsets in the same atomically published checkpoint.
    k=ck['k'];path=J/'archive/check';path.mkdir(exist_ok=True)
    for name in ('committed.csv','packets.csv'):
        with (logs/name).open('rb') as f:
            n=ck['offsets'][name];buf=f.read(n);assert len(buf)==n
        tmp=path/(name+'.tmp');tmp.write_bytes(buf);tmp.replace(path/name)
    out=subprocess.run([sys.executable,'-B','clock30.py','--check',str(path/'committed.csv'),'--budget',str(path/'packets.csv')]+(['--final'] if k==350000 else []),
       capture_output=True,text=True)
    proof=dict(k=k,sha=ck['sha'],time=time.time(),rc=out.returncode,out=out.stdout,err=out.stderr)
    append('clock.jsonl',proof)
    if out.returncode:print('CLOCK FAILURE',proof,flush=True);return proof
    if k%1000==0:
        # Read the two most recent completed packs, even if training has begun the next one.
        with (path/'committed.csv').open('r') as f:
            rows=list(__import__('collections').deque(csv.DictReader(f),maxlen=2000))
        sumcol=lambda x,n=1000:sum(int(r[x]) for r in rows[-n:])
        m=get(J/f'packet/{k-1000}.json');gg=m['gate']
        valid=[r for r in rows[-1000:] if r['segment_applied']=='1']
        steps=[k-1000]+[int(r['step']) for r in valid]+[k+1]
        pack=dict(k=k,response=sumcol('response_applied'),behavior=sumcol('behavior_applied'),ranking=sumcol('rank_applied'),
           segment=sumcol('segment_applied'),eligible=sumcol('segment_eligible'),extra=sumcol('wm_extra_open'),maxgap=max(b-a-1 for a,b in zip(steps,steps[1:])),
           cost=m['cost'],frames=m['frames'],counts=Counter(v['group'] for v in m['teach']),opportunity=Counter(v['group'] for v in m['records']),
           paired=m['pairs'],gate=gg['gate'],valid_dir=[sum(bool(r.get('significant')) and r['axis']==a and r['role']=='gate' for r in gg['rows'][:24]) for a in (0,1)],
           median_action=__import__('statistics').median([float(r['segment_action']) for r in valid]) if valid else None,
           release=sum(v.get('tail',0)>=1 for v in m['records'] if v.get('tail') is not None),
           failure=Counter(r['skip_reason'] for r in rows[-1000:] if r['skip_reason']))
        reasons=[]
        if not valid:reasons.append('no segment effect')
        if len(rows)==2000 and len(valid)<63 and sumcol('segment_applied',2000)-len(valid)<63:reasons.append('low effect for two packets')
        if any((item['EP'] or 0)>1 and item['maps']>=4 and item['n']>=8 for item in gg['gate']):reasons.append('P worse than zero')
        if k>=3000 and not any(any(r.get('significant') and r['axis']==0 and r['role']=='gate' for r in get(J/f'packet/{kk}.json')['gate']['rows'][:24]) for kk in range(k-3000,k,1000)):reasons.append('no longitudinal evidence')
        pack['warnings']=reasons
        if reasons:print('ALERT',pack)
        append('packages.jsonl',pack)
        p=J/'recent.tmp';p.write_text(json.dumps(pack));p.replace(J/'recent.json')
    return proof
def main():
 h=(J/'observe.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
 last=-1;last_dev=None;failures=Counter()
 while not (J/'STOP').exists():
    t=time.time();tr=get(J/'train.json');k=tr.get('k',0)
    c=get(J/'ck/latest.json')
    status={role:get(J/f'{role}.json') for role in ['train','eval','sample','self']}
    dev=sorted((J/'eval').glob('dev_*_raw.json'),key=lambda p:int(p.name.split('_')[1]))
    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.free,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
    data=dict(pid=os.getpid(),check=time.ctime(t),timestamp=t,k=k,stage=tr.get('stage'),ck=c.get('k',0),
        gpu=gpu.stdout.strip(),gb=round(shutil.disk_usage(J).free/1e9,1),
        roles={g:[r.get('pid'),live(r.get('pid')),r.get('stage'),int(t-r.get('when',t))] for g,r in status.items()},
        dev=get(dev[-1]) if dev else {})
    if c and c['k']!=last:
        data['clock']=verify(c);last=c['k']
    append('health.jsonl',data)
    p=J/'health.tmp';p.write_text(json.dumps(data));p.replace(J/'health.json')
    if len(dev)!=last_dev:
        print(time.ctime(),data);last_dev=len(dev)
    if k>=129000 and not live(status['self'].get('pid')) and status['self'].get('stage')!='complete' and failures['self']<2:
        with (logs/'self.log').open('a') as f:
            p=subprocess.Popen(['bash','cmd30.sh','self30.py'],stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        failures['self']+=1;print('self',p.pid)
    if status['eval'].get('stage')!='complete' and not live(status['eval'].get('pid')) and failures['eval']<2:
        with (logs/'eval.log').open('a') as f:
            p=subprocess.Popen(['bash','cmd30.sh','evaluate30.py'],stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        failures['eval']+=1;print('eval',p.pid)
    if all(status[g].get('stage')=='complete' for g in ('self','eval')):return
    time.sleep(15 if k>200 else 6)
if __name__=='__main__':main()
