"""Read-only watcher with independent event checks. Never steers the policy or starts training."""
from pathlib import Path
import csv,os,time,json,fcntl,subprocess,shutil,sys
from collections import Counter
import clock26
home=Path(__file__).resolve().parent;arm=home/'P26B';logs=arm/'logs'
def load(p):return json.loads(p.read_text())
def write(p,d):
 t=p.with_suffix('.watch.tmp');t.write_text(json.dumps(d,indent=1));t.replace(p)
def active(name):
 p=logs/(name+'.lock')
 if not p.exists():return False
 with p.open() as f:
    try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
    except BlockingIOError:return True
 return False
def window(first,events,commits,w):
 counters=Counter();lat=[];n=[];goals=set();maps=set();weak=[];warnings=[]
 for s in range(first,first+1000):
    r=json.loads(events.readline());c=next(commits)
    assert s==r['s']==int(c['s']) and c['arm']=='P26B' and c['run_id']==run
    assert r['stage']==clock26.stage(s) and tuple(int(c[k]) for k in clock26.KEYS)==clock26.plan(s)
    assert r['version']==1+(s-1)//64*64 and r['wm_shift']==0 and min(r['move'])>0
    assert r['lr']==[.0003 if s<=330000 else .0001,1e-5]
    assert s>100000 or r['lam']==0
    assert (r['value'].get('impact',0)>0)==bool(int(c['rank_effect']))
    if int(c['rank_effect']):
        maps.update(r['value']['maps']);counters.update(r['value']['sides'])
    for label,stem in [('N','teach'),('K','keep')]:
        a=r['aux'].get(label,{})
        if a:counters[label+'frames']+=a['frames']
        if label=='N' and a:
            assert a['audited'] and not (s-1)%16
            goals.add(a['maps'][0]['m']);n.append(a['parameter'])
            if sum(a['wrong'])>0:weak.append(s)
        if a.get('effect'):
            assert a['parameter']>0 and a['action']>5*a['noise'] and a['nonzero']
        assert a.get('effect',0)==int(c[stem+'_effect'])
    if int(c['bridge_due']):lat.append(r['h1diag']['via'])
    counters.update({k:int(v) for k,v in c.items() if v in ('0','1') and k not in ('s',)})
    counters['graph']+=r['graph']
 counted=load(arm/f'proof/window{s}.json')['counts']
 assert all(counters[k]==v for k,v in counted.items())
 assert len(lat)==w['bridge_due']==counters['bridge_done'] and counters['teach_due']==w['teach_due']
 p=load(arm/f'packets/{first-1}.json')
 if counters['rank_effect']<12:warnings.append('rank<12')
 if first>1 and counters['teach_improve']+load(folder/f'{first-1}.json')['counts']['teach_improve']<20:warnings.append('two-window N improvement<20')
 if not max(lat):warnings.append('no bridge gradient observed')
 if not counters['teach_sampled']:warnings.append('N empty')
 if not counters['keep_nonzero']:warnings.append('K no violation or disconnected')
 record=dict(s=s,counts=counters,N_maps=sorted(goals),rank_maps=sorted(maps),warnings=warnings,wrong_sat_N=len(weak),
   bridge_max=max(lat),bridge_min=min(lat),sat=p['sat'],median=p['med'],ys=Counter(r['y'] for r in p['auto']),solved=p['solved'],
   feedback_mae=[max((v['mean_delta'][i] for v in p['trials']),default=0.) for i in range(2)],N_param_effect=sum(v>0 for v in n))
 write(folder/f'{s}.json',record);print('CHECKED',s,warnings,p['sat'],p['solved'],flush=True)
def watch():
 guard=(logs/'monitor.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 start=1;plans=clock26.verify()
 with (logs/'events.jsonl').open() as e,(logs/'committed.csv').open() as f,(logs/'health.jsonl').open('a',buffering=1) as health:
    commits=csv.DictReader(f)
    while True:
        hb=load(arm/'heartbeat.json');a=load(arm/'restore/latest.json')
        while start+999<=a['s']:
            window(start,e,commits,plans[(start-1)//1000]);start+=1000
        r=dict(at=time.time(),last=hb['s'],status=hb['status'],age=round(time.time()-hb['at']),saved=a['s'],
           active={k:active(k) for k in ['train','eval','follow','terminal','supervisor']},load=os.getloadavg(),free=[shutil.disk_usage(d).free for d in (home,home/'bulk')])
        m=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=30)
        r['gpu']=m.stdout.strip();health.write(json.dumps(r)+'\n');write(arm/'health.json',r)
        if (arm/'STOP').exists() and not r['active']['train']:return
        if a['s']==350000 and (arm/'proof/terminal.done').exists():return
        if not r['active']['train'] and hb['s']<350000:print('NOTICE inactive',r,flush=True)
        time.sleep(45)
if __name__=='__main__':
 run=load(home/'contract.json')['run'];folder=arm/'proof/windows';folder.mkdir(exist_ok=True)
 watch()
