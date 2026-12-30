"""Post-stop safety review. Read raw frozen diagnostic policies, never access confirm."""
from gate22 import *
from panel22 import install
from worker22 import hasher,sample,drive,torch,s
from locate import find
import eval_cache,time
os.chdir(Path(__file__).resolve().parent)
assert J('stage1_gate.json')['formal']==False
eval_cache.use(s)
s.enforce_strict_fp32(s.EVAL_SEED,label='hazard-review')
torch.set_num_threads(1);s.device='cpu'
results=[];late=[];t0=time.monotonic()
for a in ('F','E','U'):
 for k in (110000,120000):
  if a=='U' and k==110000:continue
  install(a,k)
  if a!='U':
   path=Path(f'scores/diagnostic/{a}/raw/{k}.csv')
   assert J(path.with_suffix('.json'))['weights']==[H(find(a,k))]
   rows=read(path)
   assert [int(q['map_id']) for q in rows]==J('split.json')['diagnostic']
   for start in range(0,len(rows),48):
    chunk=rows[start:start+48];ids=[int(q['map_id']) for q in chunk]
    env=s.environment([s.roster[ids[0]]],s.TROOT)
    try:w=s.install(torch.load(find(a,k),mmap=True,map_location='cpu',weights_only=True)['model'],env.envs[0])
    finally:env.close()
    z=s.drive(ids,w,record=True)
    for i,q in enumerate(chunk):
     n=int(z['end'][i]);y=int(z['y'][i])
     assert (n,y)==(int(q['steps']),int(q['y']))
     u=z['a'][i,:n];v=z['motion'][i,:n,2]
     results.append(dict(a=a,k=k,m=ids[i],y=y,n=n,u0=u[0,0],s0=u[0,1],v0=v[0],v=np.mean(v),vlast=v[-1],vmax=max(v),u=np.mean(u[:,0]),positive=np.mean(u[:,0]>.99),negative=np.mean(u[:,0]<-.99),first=hasher(z['x'][i,0]),trace=hasher(z['x'][i,:n],u)))
   print('DIAG CONFIRMED',a,k,len(rows))
  if k==120000:
   rows=[r for r in read('tables/rescue.csv') if r['a']==a and int(r['k'])==119000]
   ids=[int(r['m']) for r in rows]
   if a=='E':ids+= [int(r['m']) for r in read('tables/guard.csv') if int(r['k'])==119000]
   for r in drive([sample(m) for m in dict.fromkeys(ids)]):
    late.append(dict(a=a,k=119000,version=k,m=r['m'],y=r['y'],steps=r['T'],trace=r['hash']))
assert [r['first'] for r in results[:1024]]==[r['first'] for r in results[1024:]]
tab('tables/diagnostic_motion.csv',results)
tab('tables/withdraw120.csv',late)
print('COST',len(results),sum(x['n'] for x in results),len(late),sum(x['steps'] for x in late),time.monotonic()-t0)
