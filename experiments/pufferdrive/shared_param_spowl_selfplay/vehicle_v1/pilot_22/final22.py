"""Recalculate failure reasons independently. No writes to logs, gate, or checkpoints."""
from gate22 import *
D=Path('tables')
g=J('stage1_gate.json')
assert not g['authorizes_training'] and g['recipe']==H('preregistration.json')
assert all(H(f)==h for f,h in g['input_hashes'].items())
v=[J(f'evidence/repair{i}/preregistration.json') for i in [1,2,3]]+[J('preregistration.json')]
def design(w):return {k:x for k,x in w.items() if k!='hashes'}
assert all(design(w)==design(v[0]) for w in v)
changes=[{f for f,h in u['hashes'].items() if w['hashes'][f]!=h} for u,w in zip(v,v[1:])]
assert changes==[{'pilot22.py'},{'pilot22.py'},{'worker22.py'}]
ks=[110000,120000]
def metric(z):
 x=np.array(z);return [float(x.mean()),*boot(x)]
q={};sup={};bridges=[];lag=[];cy=[];supplies={};aux=[]
last={(r['a'],r['m']):r['y'] for r in read(D/'withdraw120.csv')}
for f,col in [('rescue','auto_next'),('E_withdrawal','next_y')]:
 rows=read(D/(f+'.csv'))
 for r in rows:
  if int(r[col])<0:
   assert r['k']=='119000'
   r[col]=last[r['a'],r['m']]
 tab(D/(f+'_complete.csv'),rows)
for a in ['F','U','E']:
 arr=np.fromfile(a+'/data/steps.bin',dtype='4i4,4f4')
 assert arr.shape==(20000,) and np.all(arr['f0']==np.arange(100001,120001)[:,None])
 logs=Path(a+'/pilot_01/D/logs')
 z=json.loads((logs/'training.jsonl').read_text().splitlines()[-1])
 r=J(logs/'last_boundary.json')
 assert r['step']==z['gradient_updates']==120000 and z['new_updates']==20000
 events=[json.loads(l) for l in open(a+'/data/events.jsonl')]
 axes=[e for e in events if 'axis' in e];ce=[e for e in events if 'ce_effect' in e]
 assert len(axes)==320 and len(ce)==320 and all(e['ce_effect']>max(1e-9,e['ce_noise']*5) for e in ce)
 assert all(e['rescue_applied']<=e['pi_base']*.10001+1e-8 and e['pi_applied']<=e['pi_base']*.05001+1e-8 for e in axes if 'pi_applied' in e)
 data=[e['protect'] for e in events if 'protect' in e]
 assert (len(data)==1250)==(a=='E')
 for p in data:
  assert p['reason'] in ['safe','accepted','rejected']
  assert bool(p['take'])==bool(valid(p))
  assert all((t['score']<p['before']-1e-6 and (np.array(t['bg'])<=np.array(p['bg'])*1.05+1.1e-6).all()) for t in p['tests'] if t['accept'])
  assert p['maxdiff']<=2e-6
 z0=z['initial_counts']
 sup[a]=dict(world=z['training_world_steps']-z0['training_world_steps'],agents=z['training_agent_transitions']-z0['training_agent_transitions'],vectors=z['vector_steps']-z0['vector_steps'],wall=r['wall'],checkpoint=r['checkpoint'],downtime=r['downtime'],lr_min=arr['f1'].min(0).tolist()[:2],lr_max=arr['f1'].max(0).tolist()[:2],pid_steps=z['pid_post']['active'],pid_mean=z['pid_post']['sum_lam']/z['pid_post']['n'],ce_checks=len(ce),min_ce=min(e['ce_effect'] for e in ce),ce_maxage=max(e.get('max_age',0) for e in events),n_graph=sum(e['graph'] for e in ce),noise=max(e['noise'] for e in ce),first=[e['axis']['raw'][0] for e in axes[:1]],pi_keep=len([e for e in events if e.get('pi_effect',0)>1e-9]),E_reason=dict(Counter(p['reason'] for p in data)),take=dict(Counter(p['take'] for p in data)))
 spent=frames=0
 for k in range(100000,120000,1000):
  f=Path(J(f'{a}/data/{k}.json')['packet'])
  w=J(f.with_suffix('.json'));t=J(f.with_suffix('.trace.json'))[:128]
  assert len(t)==128 and all(x['how']=='auto' for x in t)
  ids=[x['m'] for x in t]
  if a=='F':supplies[k]=ids
  assert supplies[k]==ids
  aux.append(dict(a=a,k=k,prior_runs=spent,prior_frames=frames,n=len(t),success=sum(x['y']==0 for x in t),acc=sum(x['y'] in [1,2] for x in t),timeout=sum(x['y']==3 for x in t)))
  h=w['protect'] if a=='E' else {}
  spent+=w['runs']+sum(h.get(f,0) for f in ('short','repeat','follow'))
  frames+=w['steps']+h.get('steps',0)
  if a=='E':
   sel=[j for j in read(D/'E_withdrawal_complete.csv') if int(j['k'])==k]
   x=J('evidence/E/mechanism.json')['cycles'][(k-100000)//1000]
   cy.append(dict(**x,tracked=len(sel),wrote=sum(int(j['writes'])>0 for j in sel),kept=sum(int(j['next_y'])==0 and j['kind']=='maintain' for j in sel),recovered=sum(int(j['next_y'])==0 and j['kind']=='restore' for j in sel)))
 sup[a].update(runs=spent,frames=frames)
 for j in ks:
  rows=stats(a,'panel',j)
  large=[x for x in rows if x['large']=='1']
  frag=[x for x in rows if x['group']=='fragile']
  assert len(large)==21 and all(x['group']=='saturated' for x in large) and len(frag)==60
  bridges.append(dict(a=a,k=j,mae=np.mean([float(t['eu']) for t in large]),escape=sum(abs(float(t['a']))<1 and float(t['eu'])<abs(np.tanh(float(t['u']))-float(t['tu']))-1e-6 for t in large),auto=sum(t['y']=='0' for t in large),lost=sum(t['y']!='0' for t in frag),acc=sum(t['y'] in ['1','2'] for t in frag)))
for a in ('E','U'):
 for key,b in [(a,'x'),('F','F')]:
  rows=[r for r in bridges if r['a']==key]
  for m in ['mae','escape','auto','lost','acc']:
   z=np.mean([r[m] for r in rows]) if m=='mae' else sum(r[m] for r in rows)
   assert abs(z-g['singles'][a][b][m])<1e-9
tab(D/'matched_supply.csv',aux);tab(D/'E_cycle_closed.csv',cy)
cap=[]
for var,t in [('prior_runs','runs'),('prior_frames','frames')]:
 limit=min(sup[a][t] for a in sup)
 for a in sup:
  # Compare the 128 unassisted runs before any branch from the same cycle; keep the last complete coverage under the joint budget.
  xs=[r for r in aux if r['a']==a and r[var]<=limit]
  r=xs[-1];cap.append(dict(unit=t,limit=limit,a=a,k=r['k'],spent=r[var],success=r['success'],acc=r['acc'],timeout=r['timeout'],n=r['n'],cycles=len(xs),mean3=sum(j['success'] for j in xs[-3:])/384))
tab(D/'capped.csv',cap)
diag=read(D/'diagnostic_motion.csv')
for pool,n in [('dev',768),('diagnostic',512)]:
 for a in ('E','U'):
  d={}
  for b in (a,'F'):
   ys=[[int(r['y']) for r in stats(b,'raw',k,pool)] for k in ks]
   d[b]=np.array(ys)
  x,y=d[a],d['F']
  assert x.shape==(2,n) and y.shape==x.shape
  for k,ix in [(110000,[0]),(120000,[1]),(0,[0,1])]:
   l=x[ix];h=y[ix]
   result=dict(a=a,pool=pool,k=k,n=l.size,success=int((l==0).sum()),acc=int(np.isin(l,[1,2]).sum()),delta=int(np.isin(l,[1,2]).sum()-np.isin(h,[1,2]).sum()))
   for name,fn in [('success',lambda v:v==0),('acc',lambda v:np.isin(v,[1,2])),('timeout',lambda v:v==3)]:
    result[name+'_ci']=metric((fn(l).astype(float)-fn(h)).mean(0))
   lag.append(result)
   if a=='E' and k:
    if pool=='dev':assert result['acc_ci'][1]>0
    else:assert result['acc_ci'][0]>0
q['motion']={}
for a in ('F','E'):
 items=[t for t in diag if t['a']==a]
 q['motion'][a]={f:np.mean([float(x[f]) for x in items]) for f in ('u0','v','vmax','positive','negative','n')}
A,B=([r for r in diag if r['a']==a] for a in ['F','E'])
assert len(A)==len(B)==1024 and all((x['k'],x['m'],x['first'])==(y['k'],y['m'],y['first']) for x,y in zip(A,B))
for label,test in [('common_success',lambda a,b:a==b=='0'),('success_to_accident',lambda a,b:a=='0' and b in ('1','2')),('accident_to_success',lambda a,b:b=='0' and a in ('1','2'))]:
 z=[(x,y) for x,y in zip(A,B) if test(x['y'],y['y'])]
 q['motion'][label]=dict(pairs=len(z),**{f:np.mean([float(y[f])-float(x[f]) for x,y in z]) for f in ('u0','v','vmax','n')})
q.update(status=g['status'],formal=False,gate_sha256=H('stage1_gate.json'),inputs=len(g['input_hashes']),preserved_design=True,identity=bridges,arm=sup,comparisons=lag,failed_rule='7.7 E fragile autonomous losses and accidents both higher than F. Accident increase in both dev and diagnostic nodes. No UE or formal release.',hashes={str(p):H(p) for p in [*Path('scores/diagnostic').rglob('*.csv'),Path(__file__),Path('review22.py'),D/'diagnostic_motion.csv',D/'withdraw120.csv']})
save('evidence/safety_review.json',q)
print('review',q['motion'])
