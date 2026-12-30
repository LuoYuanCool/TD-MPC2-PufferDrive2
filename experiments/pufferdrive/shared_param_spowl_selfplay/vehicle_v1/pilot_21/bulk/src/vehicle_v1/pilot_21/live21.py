"""Read committed cycle results only. No control of trainer, no probing confirm."""
import time,os,fcntl,subprocess,json,sys
from pathlib import Path
from check21 import joint_cycle,slots,load,cycle,need,sha
from cohorts17 import write
from locate import root as R,find
logs=R/'logs'
state=(logs/'live.lock').open('a')
fcntl.flock(state,fcntl.LOCK_EX|fcntl.LOCK_NB)
def one(a,k):
 path=R/a/'data'/f'{k}.json'
 j=load(path);info=load((R/j['packet']).with_suffix('.json'));rows=j['rows']
 v=cycle(k,rows,info,'C' if a=='D' else 'D')
 need(v==j['audit'] and v['steps']==slots(k)[0],'cycle')
 q=joint_cycle(k,rows,info,100000) if a=='D' else {}
 return dict(arm=a,k=k,rank=len(v['steps']),graph=v['graph'],ratio=min(v['ratio']),min_impact=min(v['impact']),
           rescue=len(v['maps']['rescue']),different_rescue=len(set(v['maps']['rescue'])),old_enc=v['keep_enc'],old_pi=v['keep_pi'],
           different_break=len(set(v['maps']['break'])),sim=v['sim_steps'],hash=sha(path),**q)
def main():
 seen={}
 while not (logs/'stop').exists():
    phase=(logs/'phase').read_text().strip()
    for a in ['D','A']:
        b=R/f'{a}/pilot_01/D/logs/last_boundary.json'
        if not b.exists():continue
        step=load(b)['step']
        for k in range(100000,step-999,1000):
            if (a,k) in seen:continue
            v=one(a,k)
            seen[a,k]=v
            write(R/f'evidence/{a}_live.csv',[d for (arm,_),d in seen.items() if a==arm])
            print(time.strftime('%F %T'),a,k,v)
        for k in (105000,110000,115000,125000,130000,135000):
            if not (k<=step<k//20000*20000+18000) or phase.split('.')[0]!=a or (R/'dev'/a/f'{k}.json').exists():continue
            if find(a,k).is_file():
                subprocess.run(['bash','run.sh','locate.py',a,'dev',str(k)],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    if phase=='stage1_analysis':break
    time.sleep(30)
if __name__=='__main__':main()
