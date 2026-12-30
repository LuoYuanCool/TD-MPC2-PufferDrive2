from base26 import *
import clock26
from cohorts17 import key,initial
from collections import defaultdict
os.chdir(HOME)
assert sha('rosters/legal.json')=='b4b4e03278874611584ea9bf59473a7654038bd7800a1d2c5730ee42a52442b8'
assert sha('rosters/split.csv')=='bd1ec28ddfa2a22f97cf2e198b66003332b61f5cf526f6fe11a7996be308cfa7'
assert sha('split.json')=='2226987a037e1e7b48e5aa9a1f6f910024b09e0e03b3c33dd9f6fd247e48d54f'
assert rows('P26B_clock.csv')==[{k:str(v) for k,v in r.items()} for r in clock26.verify()]
legal=rd('rosters/legal.json');pool=set(legal['train']);split=rd('split.json')
r=[key(q) for q in rows('../manifests/train.csv') if q['is_sdc']=='True' and q['starts_inside_goal_radius']=='False']
index={x[0]:x for x in r};assert len(r)==len(index)==8721
assert len(pool)==5476 and pool<=set(split['uniform'])
p=defaultdict(list)
for q in rows('rosters/split.csv'):
 m=int(q['map_id']);assert key(q)==index[m];p[q['pool']].append(m)
assert all(sorted(v)==sorted(split[k]) for k,v in p.items()) and set(split)==set(p)
d=rd('official/lock.json');ext=set()
for k,v in d['sizes'].items():
 f='official/'+k+'.csv';a=rows(f);assert len(a)==v and sha(f)==d['hashes'][k]
 if k=='dev':assert list(map(key,a))==[index[i] for i in split[k]]
 else:ext.update(q['scenario_id'] for q in a)
assert not ext&{q[1] for q in r}
watch=sorted(rng(0,0,800).choice(sorted(pool),48,replace=False).tolist())
a=dict(run=RUN,arm=ARM,seed=1,eval_seed=20261119,train=sorted(pool-set(watch)),watch=watch,
 budget=350000,stages=[100000,300000,310000,330000,350000],warmup=10000,lr=[9e-5,1e-5,3e-4,1e-4],rl_ema=.05,rank=.2,N=.15,K=.1,
 eps=[.05,.02],beta=.1,bridge=[4096,64,.01],actor_h=1,replay_h=3,eval_order=['raw','ema'],
 phase='rank (s-1)%1000%64, teach (s-1)%16, bridge (s-1)%64',K_audit='first nonzero, N slots, ends and stage edges',
 offsets=[[3,.0475],[6,-.095],[6,.095],[12,-.19]],reference=[22.86,.0625],lower=[.05,.25],
 delay=10000,follow=[1000,5000,10000],origin='version collecting first exposure, floor((s-1)/1000)*1000 for teaching, record actual lag',
 diagnostic=[50000,100000,140000,200000,250000,300000,330000,350000],dev=[0,5000]+list(range(10000,350001,10000)),
 extra=sorted((set(range(100000,140001,2000))|set(range(250000,350001,2000)))-set(range(0,350001,10000))),
 confirm=[350000],official=d,paired_reps=10000,history='D20 raw 10k to 100k every 10k',
 hashes={str(f):sha(f) for f in [*Path('rosters').glob('*'),Path('split.json'),Path('P26B_clock.csv'),*Path('../manifests').glob('train.*'),*Path('P26B/pilot_01/configs').glob('*.json')]})
if Path('contract.json').exists():assert rd('contract.json')==a
else:write('contract.json',a)
print('locked',len(pool),len(watch),d['sizes'],sha('contract.json'))
folder=Path(rd('../manifests/train.json')['map_dir'])
for m in sorted(pool):
 z=initial(folder,m)
 assert (m,z['scenario_id'],z['track_id'])==index[m],m
write('P26B/proof/roster.json',dict(contract=sha('contract.json'),native_verified=len(pool),watch=watch))
print('verified native headers',len(pool))
