"""Independent health monitor. This process never launches training or returns results to the policy."""
from pathlib import Path
import csv,os,time,fcntl,json,subprocess,shutil,sys
from collections import Counter
from clock29 import expected
J=Path('job'); logs=J/'logs'
def get(p):
 return json.loads(p.read_text()) if p.is_file() else {}
def append(f,d):
 with (logs/f).open('a') as out:out.write(json.dumps(d,separators=(',',':'))+'\n')
def live(pid):
 f=Path('/proc')/str(pid)/'cmdline'
 return f.exists() and '29.py' in f.read_text()
def read_clock():
 c=Counter();gap=last=0
 p=logs/'committed.csv'
 with p.open() as f:
    for i,row in enumerate(csv.DictReader(f),1):
        if row['rank_pairs'] is None:break
        k,r,b=expected(i)
        assert int(row['step'])==i and int(row['packet_start'])==k and int(row['response_due'])==r and int(row['behavior_due'])==b
        assert int(row['base_applied']) and int(row['response_applied'])<=r and int(row['behavior_applied'])<=b
        c.update({j:int(row[j]) for j in ['response_due','response_applied','behavior_due','behavior_applied','rank_applied','base_applied']})
        if int(row['response_applied']):gap=max(gap,i-last);last=i
 c['max_response_gap']=gap;return dict(c)
def main():
 h=(J/'observe.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
 last=-1;last_dev=None;failures=Counter()
 while not (J/'STOP').exists():
    t=time.time();tr=get(J/'train.json');k=tr.get('k',0)
    c=get(J/'ck/latest.json')
    status={role:get(J/f'{role}.json') for role in ['train','eval','sample','self']}
    dev=sorted((J/'eval').glob('dev_*_raw.json'),key=lambda p:int(p.name.split('_')[1]))
    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.free,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
    data=dict(check=time.ctime(t),timestamp=t,k=k,stage=tr.get('stage'),ck=c.get('k',0),
        gpu=gpu.stdout.strip(),gb=round(shutil.disk_usage(J).free/1e9,1),
        roles={g:[r.get('pid'),live(r.get('pid')),r.get('stage'),int(t-r.get('when',t))] for g,r in status.items()},
        dev=get(dev[-1]) if dev else {})
    if c.get('k',0)//1000!=last:
        data['clock']=read_clock();last=c.get('k',0)//1000
    append('health.jsonl',data)
    p=J/'health.tmp';p.write_text(json.dumps(data));p.replace(J/'health.json')
    if len(dev)!=last_dev:
        print(time.ctime(),data);last_dev=len(dev)
    if (J/'proof/final.json').exists() and not live(status['self'].get('pid')) and status['self'].get('stage')!='complete' and failures['self']<2:
        with (logs/'self.log').open('a') as f:
            p=subprocess.Popen(['bash','cmd29.sh','self29.py'],stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        failures['self']+=1;print('self',p.pid)
    if status['eval'].get('stage')!='complete' and not live(status['eval'].get('pid')) and failures['eval']<2:
        with (logs/'eval.log').open('a') as f:
            p=subprocess.Popen(['bash','cmd29.sh','evaluate29.py'],stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        failures['eval']+=1;print('eval',p.pid)
    if all(status[g].get('stage')=='complete' for g in ('self','eval')):return
    time.sleep(60)
if __name__=='__main__':main()
