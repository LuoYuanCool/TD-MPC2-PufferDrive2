"""Additional validation. This process never updates a policy or the training manifest."""
import sim09 as sim
from core09 import *
replicate=os.environ.get('P10_REPLICATION')=='1'
out=ROOT/('replication' if replicate else 'holdout')
size,seed=(3072,20261220) if replicate else (2048,20261219)
split=out/'ids.csv'
out.mkdir(exist_ok=True)

def freeze():
    assert not split.exists()
    former=[load(MAN/f'{c}.json') for c in sim.cohorts]
    seen={r['scenario_id'] for d in former+[load(MAN/'train.json')] for r in d['scenes']}
    exclude={i for d in former for i in d['map_ids']}
    if replicate:
        with open(ROOT/'holdout/ids.csv') as f:
            for row in csv.DictReader(f):
                seen.add(row['scenario_id'])
                exclude.add(int(row['map_id']))
    order=np.random.default_rng(seed).permutation(sorted(set(range(10000))-exclude)).tolist()
    rows=[];inside=duplicate=0
    for j in range(0,len(order),48):
        ids=order[j:j+48]
        env=sim.env05.VehicleEnv(sim.VROOT,len(ids),20261119,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
        try:
            for b,i in enumerate(ids):
                x=env.slot_identity(b,0)
                assert x['map_id']==i
                if x['scenario_id'] in seen:
                    duplicate+=1;continue
                if x['start_goal_distance']<2:
                    inside+=1;continue
                seen.add(x['scenario_id'])
                rows.append(dict(map_id=i,scenario_id=x['scenario_id'],track_id=x['track_id'],initial_distance=x['start_goal_distance'],cohort='holdout'))
                if len(rows)==size:break
        finally:env.close()
        if j%480==0:print('seen',j+len(ids),'eligible',len(rows))
        if len(rows)==size:break
    assert len(rows)==size
    table(split,rows)
    dump(out/'identity.json',dict(n=len(rows),seed=seed,inside=inside,duplicate=duplicate,excluded=len(exclude),sha=digest(split)))
    print('frozen',load(out/'identity.json'))

def evaluate(name):
    assert digest(split)==load(out/'identity.json')['sha']
    if name=='A':
        cp=PARENT; w=sim.m
    else:
        if name.startswith('E'):
            folder=ROOT.parent/('pilot_09_policy_keep' if name=='E909' else 'pilot_09_policy_s'+name[1:])/'E'
        else:
            folder=ROOT/name
            assert (folder/'done.json').exists()
        cp=folder/'actor.pt'
        ck=get(cp)
        assert ck['parent_id']==digest(PARENT)
        w=ck['head']
    with open(split) as f:sim.test={int(r['map_id']):r for r in csv.DictReader(f)}
    ids=list(sim.test)
    rows=[]
    for j in range(0,len(ids),48):
        group=ids[j:j+48]
        y,end=sim.drive(group,w,'test')
        rows.extend(dict(**sim.test[i],outcome=int(u),steps=int(k)) for i,u,k in zip(group,y,end))
    counts=classifier([r['outcome'] for r in rows])
    table(out/f'{name}.csv',rows)
    dump(out/f'{name}.json',dict(name=name,checkpoint=digest(cp),counts=counts,manifest=digest(split)))
    print(name,counts,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:
        for arg in sys.argv[1:]:
            if not (out/f'{arg}.json').exists(): evaluate(arg)
