"""Deterministic Pilot22 selection. No release on a partial result."""
from audit22 import *
import subprocess,platform,importlib.metadata
def env():
 return dict(python=sys.version,executable=sys.executable,platform=platform.platform(),versions={k:importlib.metadata.version(k) for k in ['torch','numpy','tensordict','torchrl']},gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip())
def selftest():
 z=J('evidence/restart.json')['first']['Twin'];assert z['protect']['take']
 def reject(name,fn):
  try:fn()
  except (ValueError,KeyError,AssertionError):return name
  raise ValueError('accepted '+name)
 q=[]
 a=z['axis'];assert axisok(a)
 q.append(reject('steer as U',lambda:require(axisok(dict(a,du=0.)),'fake')))
 q.append(reject('missing U',lambda:require(axisok(dict(a,fixed=dict(a['fixed'],impact=0.))),'fake')))
 c=dict(k=100000,U=8,um=list(range(7)),ubetter=1,risk=1,real=1)
 cc=[dict(c,k=100000+i*1000,checks=63-i%2) for i in range(10)]
 decade('UE',cc)
 for n,bad in [('missing stage',cc[1:]),('call-only E',[dict(r,real=0) for r in cc]),('clock',[dict(r,checks=62) for r in cc])]:
  q.append(reject(n,lambda:decade('UE',bad)))
 for n,r in [('cross-wired',dict(z,enable_u=False)),('parent',dict(z,step=99961)),('duplicate',z)]:
  q.append(reject(n,lambda:slot(100000,'UE',[r,z])))
 q.append(reject('32 only',lambda:decade('U',[dict(r,U=16 if j<2 else 0) for j,r in enumerate(cc)])))
 q.append(reject('future',lambda:future(dict(mask='000111',T=6,t=3,L=3,used=[0],kept=[0],bad=[]))))
 q.append(reject('skipped Adam',lambda:audit20.accepted(dict(z,adam=99999),{})))
 return q
def register():
 assert not Path('preregistration.json').exists()
 assert not any(Path(a+'/data/events.jsonl').stat().st_size for a in ('U','F','E','UE'))
 files=['pilot22.py','fork22.py','worker22.py','panel22.py','eval22.py','run.sh','cmd.sh','extra20.py','worker.py','proof.py','audit20.py','audit22.py','gate22.py','rolling.py','locate.py','collect17.py','cohorts17.py','split.json','rosters/split.csv','rosters/panel.csv','bulk/panel.pt','evidence/parent.json','evidence/parent.sha','evidence/baseline.json','evidence/restart.json','evidence/changed.json','evidence/old.json','evidence/upstream.sha','evidence/protocol.txt','evidence/pilot22_screen.py','bulk/Common/pairs/100000.pt','bulk/Common/pairs/100000.ce.json','bulk/Common/pairs/100000.trace.json']
 files+=list(map(str,Path('eval/rosters').glob('*.*')))+list(map(str,Path('dev/D20').glob('*.csv')))
 for arm in ['F','U','E','UE']:
  for name in ['pilot_01/train.py','pilot_01/readout.py','pilot_01/pilot_model.py','pilot_01/configs/experiment.json','pilot_02_mppi/train02.py']:files.append(arm+'/'+name)
 cfg=dict(version='Pilot22-v1',run_id='P22-seed1-20261224-100k',base='D',seed=1,parent=J('evidence/baseline.json')['parent_sha256'],prompt='evidence/protocol.txt (entire ten chapters normative)',order=['U','F','E','UE'],start=100000,boundaries=[110000,120000,130000,140000],cuts=[120000,140000],stages=[0,100000,300000,310000,330000,350000],
   arms={a:flags(a) for a in ['F','U','E','UE']},formulas=dict(U='0.5 * (BCEWithLogits(2*longitudinal_mean,(teach_u+1)/2) + huber(tanh(steering_mean),teach_s,beta=.05))',cap=.10,pi_keep=.05,E='per map then frame mean; only harmful axes; first acceptable full then half limited correction',enc=.05,trigger=.05,worse=1e-6,accept=1e-6,bg='per-axis mean absolute change <=1.05*noE + 1e-6, 16 uniform frames',
    effective='impact > max(5*noise,1e-9), noise<=1e-6',tol_action=1e-6,rank='16 at 1+64j, every k >=12, gap<=128, 120/10k & 20 per side, 5 maps, .20 target, median>=.05, max<=.30, at cap <.10',Umin='1/k,40/10k,5 maps, confirmed action improvement each 10k',Echeck='(S-1) mod 16=0; 625/10k; investigate 2 consecutive empty k; real protection both decades'),
   reference='F required. Query action can be controlled. No later external control. For invalid windows take nearest unused legal window then nearest legal with replacement. No training on initial 256 in fork supervision. Native RL unchanged.',
   panel=J('evidence/panel.json'),panel_rule='Map-equal. Prelocked 21 large, 7 ordinary, 60 fragile, 116 stable. 109/119 ->110/120. Pooled endpoint MAE on original targets strictly lower vs F and one saturated case reduces error by >1e-6 off platform or independently succeeds. Report changed continuation separately. E needs net positive gain and post Actor retained vs noE on accepted events averaged per map, real both decades, fragile losses and crashes both <=F with one strict. Same tests 129/139 ->130/140.',
   harms='paired map 95% lower accident difference >0 at both raw endpoints plus same direction diagnostic; implementation review',bootstrap=[20261224,10000,2.5,97.5],budget=dict(regular=600,zero=1624,E=[48,24,24],supplement='12 original rounds; total <= regular+2400',incremental_max=120000),
   early='Do not combine if either single fails. UE early raw floor 571, param 633, safety and attainability, no bypass. All joint rules sections 7-9 before any formal warmup.',raw=[2506,571,560,68,65,56],param=[2644,633,450,40],F_gain=[31,1],release='no launch without complete stage1 PASS',refusals=selftest(),environment=env(),hashes={p:H(p) for p in files})
 save('preregistration.json',cfg)
 Path('preregistration.sha').write_text(H('preregistration.json'))
 print('LOCKED',len(files),cfg['refusals'])
def verify():
 assert Path('preregistration.sha').read_text()==H('preregistration.json')
 v=J('preregistration.json');assert v['environment']==env()
 for p,h in v['hashes'].items():require(H(p)==h,'changed '+p)
 assert selftest()==v['refusals']
def stats(a,mode,k,pool='dev'):
 d=Path('scores')/pool/a/mode
 p=d/f'{k}.csv';v=J(p.with_suffix('.json'))
 assert v['csv']==H(p) and (v['arm'],v['k'],v['mode'],v['pool'])==(a,k,mode,pool)
 ms=read(p); key=lambda x:(int(x['map_id']),x['scenario_id'],int(x['track_id']))
 expect={key(r) for r in read('rosters/split.csv') if r['pool']==('initial' if mode=='panel' else pool)}
 assert len(ms)==len(expect) and set(map(key,ms))==expect
 assert all(int(r['y']) in range(4) and 1<=int(r['steps'])<=90 for r in ms)
 return sorted(ms,key=key)
def boot(d):
 x=np.array(d,dtype=float);g=np.random.default_rng(20261224);n=len(x)
 return np.quantile(np.concatenate([x[g.integers(n,size=(250,n))].mean(1) for _ in range(40)]),[.025,.975]).tolist()
def accident(a,k,pool):
 return np.array([float(int(r['y']) in [1,2]) for r in stats(a,'raw',k,pool)])
def single(a,end,cycles,ed):
 U,E=flags(a);ks=[end-10000,end]
 rows={arm:[r for k in ks for r in stats(arm,'panel',k)] for arm in [a,'F']}
 def calc(z):
  large=[r for r in z if int(r['large'])];frag=[r for r in z if r['group']=='fragile']
  assert len(large)==42 and len(frag)==120
  return dict(mae=np.mean([float(r['eu']) for r in large]),escape=sum(abs(float(r['a']))<1 and float(r['eu'])<abs(np.tanh(float(r['u']))-float(r['tu']))-1e-6 for r in large),auto=sum(int(r['y'])==0 for r in large),lost=sum(int(r['y'])!=0 for r in frag),acc=sum(int(r['y']) in [1,2] for r in frag))
 x,f=calc(rows[a]),calc(rows['F'])
 p=dict(x=x,F=f)
 if U:p['U']=bool(x['mae']<f['mae'] and x['escape']+x['auto']>0)
 if E:
  gain=defaultdict(list)
  for r in ed:
   if r['accepted'] and end-20000<=r['k']<end:gain[r['m']].append([r['gain'],r['net']])
  p['maps']=len(gain);p['gains']=np.mean([np.mean(v,axis=0) for v in gain.values()],axis=0).tolist() if gain else [0.,0.]
  p['real']=[sum(r['real'] for r in cycles if k-10000<=r['k']<k) for k in ks]
  p['E']=bool(min(p['real'])>0 and min(p['gains'])>0 and x['lost']<=f['lost'] and x['acc']<=f['acc'] and x['lost']+x['acc']<f['lost']+f['acc'])
 p['acc_ci']=[boot(accident(a,k,'dev')-accident('F',k,'dev')) for k in ks]
 p['harm_review']=all(r[0]>0 for r in p['acc_ci'])
 p['pass']=p.get('U',True) and p.get('E',True) and not p['harm_review']
 return p
def single_gate():
 verify();result={}
 for a in ('U','F','E'):
  C,ud,ed=audit(a,120000)
  if a!='F':result[a]=single(a,120000,C,ed)
 save('evidence/singles.json',result)
 print(result)
 if not all(r['pass'] for r in result.values()):
  files=['preregistration.json','evidence/singles.json']+[str(x) for x in Path('scores/dev').rglob('*.csv')]+[str(p) for a in ['F','U','E'] for p in (Path(a)/'data').glob('*.json*')]+[a+'/data/steps.bin' for a in ('U','F','E')]
  save('stage1_gate.json',dict(status='INSUFFICIENT' if any(r['harm_review'] for r in result.values()) or not result['E']['maps'] else 'FAIL',first='7.7 single-arm gate',mechanics=True,singles=result,UE='not eligible',confirm='sealed',formal=False,authorizes_training=False,recipe=H('preregistration.json'),input_hashes={f:H(f) for f in files},thresholds=J('preregistration.json')['panel_rule']))
  return 45
 return 0
if __name__=='__main__':
 if sys.argv[1]=='lock':register()
 if sys.argv[1]=='verify':verify()
 if sys.argv[1]=='single':sys.exit(single_gate())
