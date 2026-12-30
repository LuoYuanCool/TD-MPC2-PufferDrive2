"""Evaluation-only worker. Does not pass scores to training or change checkpoints."""
from sim28 import *
import fcntl
def watch():
 h=(J/'eval.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for k in range(0,350001,1000):
    job=J/f'actors/{k}.pt';plan=J/f'eval/due_{k}.json'
    while not (job.is_file() and (k==0 or plan.is_file()) and (k<350000 or (J/'proof/final.json').exists())):
        if (J/'STOP').exists():return
        time.sleep(8)
    if k:
        due=json.loads(plan.read_text());dst=J/f'eval/retention_{k}.json'
        if not dst.exists():
            ids=list(map(int,due));assert set(ids)<=pool
            driver=Driver(k)
            results=driver.drive([free(s.roster[m]) for m in ids],ev=True)
            assert len(results)==len(ids)
            ans=[dict(m=m,y=u['y'],T=u['T'],lag=due[str(m)][0],taught=due[str(m)][1],source=due[str(m)][2]) for m,u in zip(ids,results)]
            atom(dst,dict(k=k,sha=driver.sha,tests=ans),True)
            print('FOLLOW',k,len(ids),sum(r['y']==0 for r in ans),flush=True)
    sets=[]
    if k in (0,1000,5000) or k%10000==0:sets.append('dev')
    if k==350000:sets.extend(['confirm','replication'])
    for name in sets:
        if not (J/f'eval/{name}_{k}.json').exists():evaluate(k,name)
    atom(J/'eval/heartbeat.json',dict(k=k,at=time.ctime(),pid=os.getpid(),done=k==350000),True)
 if k==350000:
    term=json.loads((J/'eval/replication_350000.json').read_text())
    assert term['sha']==json.loads((J/'proof/final.json').read_text())['sha']
    atom(J/'result.json',dict(**term,goal=2919,passed=term['counts'][0]>=2919),True)
if __name__=='__main__':watch()
