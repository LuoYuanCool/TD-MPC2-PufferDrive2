from pathlib import Path
import json
from time import perf_counter
root=Path(__file__).resolve().parent
def base(arm):
    return root.parent/'pilot_18' if arm=='H' else (root.parent/'pilot_20/D' if arm=='D20' else root/arm)
def find(arm,k):
    p=base(arm)
    stage='pilot_01/common' if k<=100000 else ('pilot_01/D' if k<=300000 else ('pilot_02_mppi/T1' if k<=310000 else ('pilot_03_actor/R0' if k<=330000 else 'pilot_05_ego/R0-LR')))
    return p/stage/f'checkpoints/step-{k:08d}.pt'
def evaluation(arm,k,pool='dev'):
    import torch
    import collect17 as sim
    from cohorts17 import digest,key,read,write
    p=find(arm,k)
    ck=sim.get(p)
    assert ck['gradient_updates']==k
    path=root/pool/arm
    path.mkdir(parents=True,exist_ok=True)
    roster=root/'eval/rosters/dev.csv'
    maps=read(roster)
    assert list(map(key,maps))==[key(sim.roster[i]) for i in sim.dev]
    if pool!='dev':
        from cohorts17 import initial
        maps=[initial(Path(sim.TROOT),m) for m in json.loads((root/'split.json').read_text())[pool]]
    target=path/f'{k}.csv'
    done=path/f'{k}.json'
    if done.exists():
        j=json.loads(done.read_text())
        assert digest(target)==j['csv'] and digest(p)==j['sha']
        return
    start=perf_counter()
    sim.device='cpu'
    env=sim.environment(maps[:1],sim.TROOT)
    try:w=sim.install(ck['model'],env.envs[0])
    finally:env.close()
    results=[]
    for i in range(0,len(maps),48):
        chunk=maps[i:i+48]
        y,n=sim.rollout(chunk,sim.TROOT,w)
        results.extend(dict(**r,y=int(v),steps=int(t)) for r,v,t in zip(chunk,y,n,strict=True))
    write(target,results)
    j=dict(arm=arm,k=k,counts=[sum(x['y']==c for x in results) for c in range(4)],seconds=perf_counter()-start,sha=digest(p),csv=digest(target))
    sim.dump(done,j)
    print('DEV',arm,k,j['counts'])
if __name__=='__main__':
    import torch,sys,collect17 as sim
    import eval_cache
    eval_cache.use(sim)
    sim.enforce_strict_fp32(sim.EVAL_SEED,label='dev20')
    torch.set_num_threads(1)
    for k in sys.argv[3:]:evaluation(sys.argv[1],int(k),sys.argv[2])
