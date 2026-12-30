"""Secondary analyses of the locked two-node screen. Read-only with respect to the run."""
from gate22 import *
import itertools
dest=Path('tables');dest.mkdir(exist_ok=True)
A=['U','F','E']
if Path('scores/dev/UE/raw/120000.json').exists():A+=['UE']
K=[110000,120000]
d=J('split.json')
scene={int(r['map_id']):r['scenario_id'] for r in read('../manifests/train.csv')}
assert len(set(scene.values()))==len(scene)==10000
outside={r['scenario_id'] for f in Path('eval/rosters').glob('*.csv') if f.stem!='dev' for r in read(f)}
assert not outside.intersection(scene.values())
ex=[]
for a in ['parent']+A:
 path=Path('../pilot_20/D/pilot_01/common/logs/episodes.jsonl' if a=='parent' else a+'/pilot_01/D/logs/episodes.jsonl')
 rl={int(json.loads(l)['map_id']) for l in open(path)}
 o=dict(a=a,base_maps=len(rl),external_scenarios=len(outside),cross=0)
 for b in d:o[b]=len(rl&set(d[b]))
 if a!='parent':
  added=set()
  for l in open(Path(a)/'data/events.jsonl'):
   r=json.loads(l)
   added.update(r.get('ce_maps',[])+r.get('keep_maps',[])+r.get('protect',{}).get('maps',[]))
  for k in range(100000,120000,1000):
   data=J(Path(a)/'data'/f'{k}.json')
   added.update(t['m'] for t in J(Path(data['packet']).with_suffix('.trace.json')))
  o['added_maps']=len(added)
  for b in d:
   o['added_'+b]=len(added&set(d[b]))
   if b!='uniform':assert not o['added_'+b]
  o['sp_only']=len(added-set(d['uniform']))
 ex.append(o)
tab(dest/'exposure.csv',ex)
def add(name,a,b,x,y,metric='success'):
 dx=np.array(x,dtype=float)-np.array(y,dtype=float)
 if dx.ndim>1:dx=dx.mean(0)
 lo,hi=boot(dx)
 intervals.append(dict(group=name,a=a,ref=b,metric=metric,maps=len(dx),a_avg=np.mean(x),b_avg=np.mean(y),delta=dx.mean(),low=lo,high=hi))
intervals=[];cases=[]
for a in [s for s in A if s!='F']:
 for name in ['saturated','fragile','stable','ordinary']:
  dat={}
  for b in (a,'F'):
   rows=[[r for r in stats(b,'panel',k) if r['group']==name] for k in K]
   ids=[[r['map_id'] for r in z] for z in rows];assert ids[0]==ids[1]
   y=np.array([[int(r['y']) for r in z] for z in rows])
   u=np.array([[float(r['eu']) for r in z] for z in rows])
   s=np.array([[float(r['es']) for r in z] for z in rows])
   dat[b]=dict(success=y==0,acc=np.isin(y,[1,2]),maeu=u,maes=s,both=(y==0).all(0),acc_any=np.isin(y,[1,2]).any(0))
   if b==a:ref=ids
   else:assert ids==ref
  for m in dat[a]:add(name,a,'F',dat[a][m],dat['F'][m],m)
 for pool in ['dev','diagnostic']:
  x,y=[np.array([[int(r['y']) for r in stats(b,'raw',k,pool)] for k in K]) for b in (a,'F')]
  add(pool,a,'F',x==0,y==0)
  add(pool,a,'F',np.isin(x,[1,2]),np.isin(y,[1,2]),'acc')
  add(pool,a,'F',x==3,y==3,'timeout')
  add(pool,a,'F',(x==0).all(0),(y==0).all(0),'both')
keys=sorted([(int(r['map_id']),r['scenario_id'],int(r['track_id'])) for r in read('dev/D20/100000.csv')])
def aligned(rows):
 r=sorted(rows,key=lambda z:int(z['map_id']))
 assert [(int(x['map_id']),x['scenario_id'],int(x['track_id'])) for x in r]==keys
 return np.array([int(x['y']) for x in r])
past=np.stack([aligned(read(f'dev/D20/{i}.csv')) for i in range(10000,100001,10000)])
stable=(past[-3:]==0).all(0);lost=(past[-2]==0)&(past[-1]!=0);weak=~(stable|lost)
for mode in ['raw','param']:
 raw=read('evidence/param20.csv')
 z={a:np.stack([aligned(stats(a,mode,k)) for k in K]) for a in A}
 z['D20']=np.stack([aligned(read(f'dev/D20/{k}.csv') if mode=='raw' else [r for r in raw if int(r['k'])==k]) for k in K])
 for a in A:
  for b in ['D20','F']:
   if b==a:continue
   x,y=z[a],z[b]
   add(mode+'_stable',a,b,np.isin(x[:,stable],[1,2]).any(0),np.isin(y[:,stable],[1,2]).any(0),'ever_acc')
   add(mode+'_stable',a,b,(x[:,stable]==0).all(0),(y[:,stable]==0).all(0),'both')
   add(mode+'_weak',a,b,(x[:,weak]==0).all(0),(y[:,weak]==0).all(0),'both')
   add(mode+'_all',a,b,x==3,y==3,'timeout')
   add(mode+'_all',a,b,(x==0).all(0),(y==0).all(0),'both')
 if 'UE' in A:
  for name,f in [('ok',lambda t:t==0),('acc',lambda t:np.isin(t,[1,2])),('timeout',lambda t:t==3)]:
   v=sum(sign*f(z[arm]).astype(int) for arm,sign in [('UE',1),('U',-1),('E',-1),('F',1)])
   add(mode+'_interaction','UE-U','E-F',v,np.zeros_like(v),name)
tab(dest/'intervals.csv',intervals)
for a in A:
 for k in K:
  before=stats(a,'panel',k-1000)
  after=stats(a,'panel',k)
  comp=stats('F','panel',k)
  for u,v,w in zip(before,after,comp):
   if v['group'] not in ('saturated','ordinary','fragile','stable'):continue
   assert u['map_id']==v['map_id']==w['map_id']
   cases.append(dict(a=a,k=k,mid=v['map_id'],group=v['group'],conditional=v['conditional'],tu=v['tu'],start_u=u['raw_u'],end_u=v['raw_u'],initial_error=abs(np.tanh(float(v['u']))-float(v['tu'])),eu0=u['eu'],eu=v['eu'],es0=u['es'],es=v['es'],F_eu=w['eu'],F_es=w['es'],y0=u['y'],y=v['y'],F_y=w['y'],release=v['release'],teach=v['teach'],actor=v['a'],escape=int(abs(float(v['a']))<1 and float(v['eu'])<abs(np.tanh(float(v['u']))-float(v['tu']))-1e-6)))
tab(dest/'follow_panel.csv',cases)
for a in ('E','UE'):
 if a not in A:continue
 rows=read(f'evidence/{a}/protection.csv')
 pm=[]
 for k in range(100000,120000,1000):
  d0=J(Path(J(f'{a}/data/{k}.json')['packet']).with_suffix('.json'))['protect']
  next_y={int(r['m']):int(r['y']) for r in J(Path(J(f'{a}/data/{k+1000}.json')['packet']).with_suffix('.json'))['protect']['autonomous']} if k<119000 else {}
  for t in d0['checks']:
   v=[x for x in rows if int(x['k'])==k and int(x['m'])==t['m']]
   vm=[x for x in v if int(x['accepted'])]
   pm.append(dict(a=a,k=k,m=t['m'],kind=t['kind'],layer=t['layer'],L=t['L'],risk=len(v),writes=len(vm),positive=sum(float(x['net'])>1e-6 for x in vm),gain=sum(float(x['gain']) for x in vm),net=sum(float(x['net']) for x in vm),next_y=next_y.get(t['m'],-1)))
 tab(dest/(a+'_withdrawal.csv'),pm)
print('SUPPLEMENT',len(intervals),len(cases))
