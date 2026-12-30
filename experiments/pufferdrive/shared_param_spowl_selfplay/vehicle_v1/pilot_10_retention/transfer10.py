"""Diagnostic only: evaluate unassisted policies on training maps that had no Pilot 08 demo."""
from fit10 import *
seed=int(sys.argv[1])
folder=ROOT/'transfer';folder.mkdir(exist_ok=True)
ids=np.setdiff1d(failed,schedule(seed)[0]['repair']).tolist()
assert set(ids)<=trainids and len(ids)==484
row={i:dict(map_id=i,scenario_id=train[i]['scenario_id'],track_id=train[i]['track_id'],
            queries=0,verified=0,visits=0) for i in ids}
for j in range(6):
    for v in get(ROOT/f'I{seed}/data{j}.pt')['extra']:
        x=row[v['map_id']]
        x['queries']+=v['tried']
        x['verified']+=int(v['selected']>0)
        x['visits']+=1
assert all(x['visits']==2 for x in row.values())
for g in ('A','G','H','I'):
    w=m if g=='A' else get(ROOT/f'{g}{seed}/actor.pt')['head']
    results=[]
    for j in range(0,len(ids),48):
        results+=drive(ids[j:j+48],w)[0].tolist()
    for i,y in zip(ids,results):row[i][g]=y
    print(seed,g,classifier(results),flush=True)
table(folder/f'{seed}.csv',list(row.values()))
