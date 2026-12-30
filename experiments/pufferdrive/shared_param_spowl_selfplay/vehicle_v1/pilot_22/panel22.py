from worker import *
from locate import find
import csv
from cohorts17 import digest,key,read,write
split=s.load(root/'split.json')
ids=split['initial']
def init():
 s.enforce_strict_fp32(s.EVAL_SEED,label='panel22')
 s.device='cpu';torch.set_num_threads(1);s.TROOT=str(root/'cache/uniform')
def install(a,k):
 ck=torchload(find(a,k));assert ck['gradient_updates']==k
 env=s.environment([s.roster[ids[0]]],s.TROOT)
 try:s.install(ck['model'],env.envs[0])
 finally:env.close()
def raw(x):
 z=s.encode(x)
 for n in ['_pi.0','_pi.1']:z=torch.nn.functional.mish(s.ln(s.lin(z,s.m,n),s.m,n))
 return s.lin(z,s.m,'_pi.2').detach()
def check(b,r):
 t=r['t'];assert b['m']==r['m'] and min(b['T'],r['T'])>t
 assert np.array_equal(b['x'][:t+1],r['x'][:t+1]) and np.array_equal(b['a'][:t],r['a'][:t])
def lock():
 assert not Path('bulk/panel.pt').exists()
 assert len(set(sum(split.values(),[])))==8721
 allrows=[]
 for name,ms in split.items():
  for m in ms:allrows.append(dict(pool=name,map_id=m,scenario_id=s.roster[m]['scenario_id'],track_id=s.roster[m]['track_id']))
 assert len(set(r['scenario_id'] for r in allrows))==len(allrows)
 write(root/'rosters/split.csv',allrows)
 for f in (root/'eval/rosters').glob('*.csv'):
  if f.stem!='dev':assert not set(r['scenario_id'] for r in allrows)&set(r['scenario_id'] for r in read(f))
 runs=steps=0
 def run(jobs):
  nonlocal runs,steps
  z=drive(jobs);runs+=len(z);steps+=sum(r['T'] for r in z);return z
 hist={}
 for k in [80000,90000,100000]:
  install('D20',k)
  hist[k]=base={b['m']:b for b in run([sample(m) for m in ids])}
  print('autonomous',k,Counter(b['y'] for b in base.values()))
 jobs=[]
 for i,m in enumerate(ids):
  b=base[m];n=b['T']
  if yes(b):
   # Real earlier failed segment when available. Otherwise test adverse steering and braking.
   bad=next((hist[k][m] for k in (90000,80000) if not yes(hist[k][m])),None)
   if bad:
    length=min(n,bad['T']);diff=np.max(abs(b['a'][:length]-bad['a'][:length]),1)
    t=int(np.argmax(diff>.1));alt=bad['a'][t:]
   else:t=min(n-1,i%12);alt=np.array([-1,1 if i%2 else -1],'f')
   for L in [1,3,6]:
    if alt.ndim==1 or len(alt)>=L:jobs.append(sample(m,t,L,'fragile',alt))
  else:
   for t in sorted(set([0,n//3,n//2,max(n-7,0),max(n-3,0)])):
    old=b['a'][t]
    for uv in [(-old[0],old[1]),(0,old[1]),(-old[0],-1),(-old[0],1),(old[0],0),(.5,-.5),(.5,.5)]:
     jobs.append(sample(m,t,1,'rescue',np.array(uv,'f')))
 options=defaultdict(list)
 for j,r in zip(jobs,run(jobs)):
  m=r['m'];b=base[m];t=j['t'];check(b,r)
  if yes(r)!=yes(b) and r['T']>=t+j['L']:
   options[m].append((j,r))
 print('initial flips',len(options),sum(not yes(base[m]) for m in options))
 # For unresolved failures use the earlier autonomous tape or independent bounded actions to find conditional single actions.
 c=Cycle('Panel',None,100000,{},'parent');c.base=base
 js=[]
 for i,m in enumerate(ids):
  if yes(base[m]) or m in options:continue
  for v in (90000,80000):
   r=hist[v][m]
   if yes(r):js.append(sample(m,0,r['T'],'old',r['a']))
  for j in range(8):js.append(c.trial(base[m],i+j))
 for r in run(js):c.offer(r)
 pp=[]
 while c.offers:
  order=list(dict.fromkeys(r['m'] for r in c.offers))[:4]
  pending=[r for r in c.offers if r['m'] not in order]
  c.offers=[r for r in c.offers if r['m'] in order];c.pairs=[];c.locate();pp+=c.pairs;c.offers=pending
 for p in pp:
  m=p['m'];t=p['t'];z=np.vstack((p['prefix'],p['teach']));j=sample(m,0,t+1,'conditional',z)
  r=run([j])[0];assert yes(r);options[m].append((j,r))
 data={};rows=[];verify=[]
 for m in ids:
  b=base[m];group='other';t=0;ref=b;L=0;target=b['a'][0];prefix=np.empty((0,2),'f')
  if options[m]:
   j,r=min(options[m],key=lambda v:(v[0]['L'],v[0]['t'],-abs(float(v[1]['a'][v[0]['t'],0]-b['a'][v[0]['t'],0]))))
   verify.append((j,r));L=j['L'];t=j['t']
   if yes(b):group='fragile';target=b['a'][t]
   else:
    group='ordinary';ref=r
    if j['how']=='conditional':t=L-1;L=1
    target=r['a'][t]
   prefix=ref['a'][:t].copy()
   bad=r['a'][t:t+L] if yes(b) else None
  elif all(yes(h[m]) for h in hist.values()):group='stable'
  x=ref['x'][t];u=raw(x[None])[0,:2];a=u.tanh().numpy()
  large=bool(abs(a[0]-target[0])>.1 and group=='ordinary')
  if large and abs(a[0])==1:group='saturated'
  row=dict(map_id=m,scenario_id=s.roster[m]['scenario_id'],track_id=int(s.roster[m]['track_id']),group=group,large=int(large),t=t,L=L,initial=int(b['y']),at80=hist[80000][m]['y'],at90=hist[90000][m]['y'],u=float(u[0]),steer=float(u[1]),tu=float(target[0]),ts=float(target[1]),conditional=int(not np.array_equal(prefix,b['a'][:t])),trace=ref['hash'],alt=options[m][0][1]['hash'] if options[m] else '')
  rows.append(row);data[m]=dict(row=row,x=x.copy(),prefix=prefix,target=target.copy(),bad=bad if group=='fragile' else None)
 for (_,v),r in zip(verify,run([q[0] for q in verify])):assert eq(v,r)
 print('panel',Counter(r['group'] for r in rows),sum(r['large'] for r in rows))
 write(root/'rosters/panel.csv',rows)
 s.save(root/'bulk/panel.pt',data)
 s.dump(root/'evidence/panel.json',dict(runs=runs+c.stats['runs'],steps=steps+c.stats['steps'],sha=digest(root/'bulk/panel.pt'),groups=dict(Counter(r['group'] for r in rows))))
if __name__=='__main__':
 init();lock()
