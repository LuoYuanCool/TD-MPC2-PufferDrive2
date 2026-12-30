from net32 import *
import csv
from cohorts17 import initial,key
pool=set(json.loads((HOME/'rosters/legal.json').read_text())['train'])
pool-=set(json.loads((HOME/'watch.json').read_text()))
splits=json.loads((HOME/'split.json').read_text())
assert len(pool)==5428 and not any(pool.intersection(x) for x in [splits[g] for g in ('diagnostic','dev','confirm','initial')])
from cohorts17 import key

def verify():
 rows=[]
 for i in sorted(pool):
    r=initial(HOME/'maps',i)
    rows.append(r)
 assert all((HOME/'maps'/f'map_{i:03d}.bin').is_file() for i in range(10000))
 with (J/'proof/pool.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 h={};ids={r['scenario_id'] for r in rows}
 for name,d in json.loads((HOME/'official/lock.json').read_text())['hashes'].items():
    path=HOME/f'official/{name}.csv';assert sha(path)==d
    ext=list(csv.DictReader(path.open()))
    assert not ids.intersection(r['scenario_id'] for r in ext)
    if name=='dev':assert set(map(key,ext))=={key(initial(HOME/'maps',i)) for i in splits[name]}
    h[name]=dict(n=len(ext),sha=d)
 atom(J/'proof/isolation.json',dict(official=h,ids=len(rows),normal=10000,dev_exposed_to_native_pool=768,
      hashes={p:sha(HOME/p) for p in ('watch.json','rosters/legal.json','split.json')}),True)
 print('LEGAL',len(rows),len(ids),h)
if __name__=='__main__':verify()
