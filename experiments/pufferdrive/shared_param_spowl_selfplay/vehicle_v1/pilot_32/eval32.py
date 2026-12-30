"""All initially active cars, one frozen raw actor, self-play. This process never uses a GPU."""
from net32 import *
import sys,csv,numpy as np
from types import SimpleNamespace
guard()
os.environ['P11_WOMD']='0'
sys.path.insert(0,str(HOME.parent/'pilot_11'))
import model11
from common_sp import enforce_strict_fp32,EVAL_SEED
from eval11 import rollout
from allcar31 import GRID,save_all,read,metric
model11.env._private_bridge.__globals__['BUILD']=J/'cache'
def evaluate():
    this_lock=lock('eval')
    enforce_strict_fp32(EVAL_SEED,label=RUN+'-self')
    torch.set_num_threads(1)
    roster=HOME/'official/dev.csv'
    assert EVAL_SEED==20261119 and sha(roster)==json.loads((HOME/'official/lock.json').read_text())['hashes']['dev']
    with roster.open() as f:cases=[dict(r,cohort='dev') for r in csv.DictReader(f)]
    assert len(cases)==768
    for k in sorted((*GRID,98000)):
        out=J/f'eval_all/{k}.csv'
        meta=out.with_suffix('.json')
        if out.is_file() and meta.is_file():
            rec=json.loads(meta.read_text())
            if sha(out)==rec['csv'] and rec['run']==RUN:continue
        while True:
            if (J/'STOP').exists():return
            latest=json.loads((J/'ck/latest.json').read_text()) if (J/'ck/latest.json').exists() else {'k':0}
            if k<=latest['k'] and (J/f'snap/{k}.pt').exists() and (k!=350000 or (J/'proof/final.json').exists()):break
            status('eval',k,'waiting',committed=latest['k'])
            time.sleep(45)
        t=time.time()
        pi,d=get_actor(k)
        if k==350000:assert d==json.loads((J/'proof/final.json').read_text())['actor']
        m=SimpleNamespace(encode=lambda x,task:torch.cat([state_from_obs(x),pi.e(x)],-1),_pi=pi.head)
        ag=SimpleNamespace(device='cpu',model=m)
        rows=[]
        for i in range(0,len(cases),16):
            if (J/'STOP').exists():return
            status('eval',k,'running',offset=i)
            rows.extend(rollout(ag,False,str(HOME/'maps'),cases[i:i+16],True))
        save_all(out,rows)
        n=sum(v['steps'] for v in rows)
        result=dict(run=RUN,k=k,version='raw',formal=k!=98000,actor=d,seed=EVAL_SEED,n=len(rows),sdc=sum(v['is_sdc'] for v in rows),
            frames=n,sat_long=sum(v['sat_accel'] for v in rows)/n,sat_turn=sum(v['sat_steer'] for v in rows)/n,
            csv=sha(out),seconds=time.time()-t,**metric(read(out)))
        atom(meta,result,True);print(result)
    status('eval',350000,'complete',n=len(GRID))
if __name__=='__main__':evaluate()
