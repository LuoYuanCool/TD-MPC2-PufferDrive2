"""Independent self-play endpoint only. Shares no learner state with WOMD traffic."""
from net29 import *
import sys,csv,numpy as np
from types import SimpleNamespace
guard()
os.environ['P11_WOMD']='0'
sys.path.insert(0,str(HOME.parent/'pilot_11'))
import model11
from common_sp import enforce_strict_fp32,EVAL_SEED
from eval11 import scenarios,rollout
from cohorts17 import key,read,directory
model11.env._private_bridge.__globals__['BUILD']=HOME/'P29/cache'
def evaluate():
 h=lock('self')
 final=json.loads((J/'proof/final.json').read_text())
 assert final['run']==RUN and final['k']==350000
 import subprocess
 with (J/'logs/follow_end.log').open('a') as f:
    proc=subprocess.run(['bash','cmd29.sh','last_follow29.py'],stdout=f,stderr=subprocess.STDOUT)
 log('exit.jsonl',dict(role='end_follow',k=350000,rc=proc.returncode))
 enforce_strict_fp32(EVAL_SEED,label='P29/self')
 torch.set_num_threads(1)
 info=json.loads((HOME/'official/lock.json').read_text())
 assert EVAL_SEED==20261119
 for name in ('raw','ema'):
    pi,d=get_actor(350000 if name=='raw' else name)
    assert d==final['actor' if name=='raw' else 'ema']
    m=SimpleNamespace(encode=lambda x,task:torch.cat([state_from_obs(x),pi.e(x)],-1),_pi=pi.head)
    ag=SimpleNamespace(device='cpu',model=m)
    for split in info['sizes']:
        path=J/f'eval/self_{split}_350000_{name}.csv';out=path.with_suffix('.json')
        if out.exists():
            assert json.loads(out.read_text())['csv']==sha(path)
            continue
        roster=HOME/f'official/{split}.csv'
        assert sha(roster)==info['hashes'][split]
        cases=[dict(r,cohort=split) for r in read(roster)]
        folder=directory(split)
        if split=='dev':folder=str(HOME/'maps')
        rows=scenarios('self')[1] if split=='test' else cases
        result=[]
        for i in range(0,len(rows),16):
            if (J/'STOP').exists():return
            status('self',350000,split,version=name,offset=i,total=len(rows))
            result.extend(r for r in rollout(ag,False,folder,rows[i:i+16],True) if r['is_sdc'] and r['initial_distance']>=2)
        assert list(map(key,result))==list(map(key,cases))
        tmp=path.with_suffix('.tmp')
        with tmp.open('w') as f:
            w=csv.writer(f);w.writerow(['map_id','scenario_id','track_id','y','steps','initial_distance','bearing_deg','v0'])
            for r,u in zip(result,cases):w.writerow([*key(r),r['outcome'],r['steps'],u['initial_distance'],u['bearing_deg'],u['v0']])
        os.replace(tmp,path)
        meta=dict(run=RUN,k=350000,version=name,sha=d,traffic='self',split=split,n=len(result),seed=EVAL_SEED,
           counts=np.bincount([r['outcome'] for r in result],minlength=4).tolist(),csv=sha(path))
        atom(out,meta,True);print(meta)
 status('self',350000,'complete')
if __name__=='__main__':evaluate()
