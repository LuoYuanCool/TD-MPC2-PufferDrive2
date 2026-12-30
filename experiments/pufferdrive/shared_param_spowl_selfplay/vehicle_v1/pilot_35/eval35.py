"""All initially active cars, one frozen raw actor, self-play. This process never uses a GPU."""
from net35 import *
import sys,csv,numpy as np
from types import SimpleNamespace
guard()
os.environ['P11_WOMD']='0'
sys.path.insert(0,str(HOME.parent/'pilot_11'))
import model11
from common_sp import enforce_strict_fp32,EVAL_SEED
from eval11 import rollout
from cohorts17 import initial
from allcar31 import GRID,save_all,read,metric
model11.env._private_bridge.__globals__['BUILD']=J/'cache'
from collections import Counter
priority={1000,5000,10000,25000,64000,98000,350000,*GRID,*range(50000,61000,1000),*range(10000,350001,10000)}
def drive(pi,cases):
    rows=[]
    for i in range(0,len(cases),16):
        if (J/'STOP').exists():raise SystemExit
        batch=cases[i:i+16];steer=[];start=[]
        def head(z):
            u=pi.head(z)
            if not start:start.append(torch.stack([z[...,2],u[...,0],u[...,0].tanh()],-1).cpu().numpy())
            if len(steer)<11:steer.append(u[...,1].tanh().cpu().numpy())
            return u
        m=SimpleNamespace(encode=lambda x,task:torch.cat([state_from_obs(x),pi.e(x)],-1),_pi=head)
        out=rollout(SimpleNamespace(device='cpu',model=m),False,str(HOME/'maps'),batch,True)
        lengths={}
        for v in out:lengths[v['map_id']]=max(lengths.get(v['map_id'],0),v['steps'])
        for v,b in zip(out,start[0]):v.update(steer=[],speed0=float(b[0]),mu0=float(b[1]),acc0=float(b[2]))
        for t,actions in enumerate(steer):
            active=[v for v in out if lengths[v['map_id']]>t]
            assert len(active)==len(actions)
            for v,a in zip(active,actions):
                if v['steps']>t:v['steer'].append(float(a))
        rows.extend(out)
    return rows
def save(out,k,h,rows,confirm=False):
    keys=['map_id','scenario_id','track_id','is_sdc','outcome','steps','sat_accel','sat_steer','bearing_deg','initial_distance','speed0','mu0','acc0']
    assert len(set((v['map_id'],v['track_id']) for v in rows))==len(rows)
    assert all(v['outcome'] in (0,1,2,3) and 1<=v['steps']<=90 for v in rows)
    if not confirm:assert len(rows)==4861 and sum(v['is_sdc'] for v in rows)==768
    tmp=out.with_suffix('.writing')
    with tmp.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['map_id','scenario_id','track_id','sdc','y','steps']+keys[6:]+[f'steer_{i}' for i in range(11)])
        for v in rows:w.writerow([v[n] for n in keys]+v['steer']+['']*(11-len(v['steer'])))
    tmp.replace(out)
    by={}
    for v in rows:by.setdefault(v['map_id'],[]).append(v['outcome'])
    n=sum(v['steps'] for v in rows)
    changes=[u for v in rows for u in np.abs(np.diff(v['steer']))]
    group=[v for v in rows if abs(v['bearing_deg'])>=20]
    stat=dict(run=RUN,k=k,whole=sum(int(not any(z)) for z in by.values()),maps=len(by),version='raw',split='confirm' if confirm else 'dev',actor=h,seed=EVAL_SEED,n=len(rows),
        sdc=int(sum(v['is_sdc'] for v in rows)),frames=n,sat_long=sum(v['sat_accel'] for v in rows)/n,
        sat_turn=sum(v['sat_steer'] for v in rows)/n,large=len(group),large_ok=sum(int(v['outcome']==0) for v in group),
        steer0=float(np.mean([abs(v['steer'][0]) for v in rows])),steer_change10=float(np.mean(changes)),
        csv=sha(out),**metric(dict(enumerate([v['outcome'] for v in rows]))))
    atom(out.with_suffix('.json'),stat,True);print('RESULT',stat)
    return stat

def evaluate():
    gate=lock('eval');enforce_strict_fp32(EVAL_SEED,label=RUN+'-self')
    torch.set_num_threads(1);roster=HOME/'official/dev.csv'
    assert EVAL_SEED==20261119 and sha(roster)==json.loads((HOME/'official/lock.json').read_text())['hashes']['dev']
    with roster.open() as f:cases=[dict(r,cohort='dev') for r in csv.DictReader(f)]
    assert len(cases)==768
    from diagnostics35 import extra
    grid=set(range(1000,350001,1000));done={}
    for k in grid:
        out=J/f'eval_all/{k}.csv'
        if out.with_suffix('.json').exists() and out.exists():
            z=json.loads(out.with_suffix('.json').read_text())
            if z['run']==RUN and z['k']==k and z['csv']==sha(out):done[k]=z
    while len(done)<350 and not (J/'STOP').exists():
        latest=json.loads((J/'ck/latest.json').read_text()) if (J/'ck/latest.json').is_file() else dict(k=0)
        ready=[k for k in grid-done.keys() if k<=latest['k'] and (J/f'snap/{k}.pt').is_file() and (k<350000 or (J/'proof/final.json').exists())]
        if not ready:
            status('eval',min(grid-done.keys()),'waiting',committed=latest['k'],evaluated=len(done));time.sleep(18);continue
        k=min(ready,key=lambda t:(t not in priority,t))
        pi,h=get_actor(k)
        ck=next(json.loads(t) for t in reversed((J/'logs/checkpoints.jsonl').read_text().splitlines()) if json.loads(t)['k']==k)
        assert h==ck['actor'] and ck['run']==RUN
        status('eval',k,'running',pending=len(ready),evaluated=len(done))
        done[k]=save(J/f'eval_all/{k}.csv',k,h,drive(pi,cases))
        try:extra(k,pi,h,cases)
        except Exception:
            import traceback
            traceback.print_exc()
    if (J/'STOP').exists():return
    best=max(done,key=lambda k:(done[k]['success'],-k))
    pick=J/'diagnosis/selected.json'
    if pick.exists():assert json.loads(pick.read_text())['k']==best
    else:atom(pick,done[best],True)
    dst=J/'diagnosis/confirm.csv'
    if not dst.with_suffix('.json').exists():
        confirm=json.loads((HOME/'split.json').read_text())['confirm']
        assert len(confirm)==len(set(confirm))==512 and not set(confirm)&{int(r['map_id']) for r in cases}
        rows=[dict(initial(HOME/'maps',i),cohort='confirm') for i in confirm]
        pi,h=get_actor(best);assert h==done[best]['actor']
        status('eval',best,'confirm');save(dst,best,h,drive(pi,rows),True)
    assert sha(dst)==json.loads(dst.with_suffix('.json').read_text())['csv']
    for k in sorted(done):
        if not (J/f'diagnosis/check_{k}.json').is_file():
            pi,h=get_actor(k);extra(k,pi,h,cases)
    status('eval',350000,'complete',n=len(done),selected=best)
if __name__=='__main__':evaluate()
