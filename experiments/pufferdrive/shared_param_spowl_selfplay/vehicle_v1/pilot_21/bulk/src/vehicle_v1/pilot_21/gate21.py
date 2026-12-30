"""Locked, paired intermediate screen. No synthetic or selected-best node can release a full run."""
import sys,json,hashlib,os
import numpy as np
from pathlib import Path
from cohorts17 import key,read,write,digest
from locate import root as R,find
from check21 import audit,load,need,sha
from extra20 import write as atomic
base=load(R/'baseline.json')
nodes=base['dev']['nodes']
refs=['D20','A']
def mask(y):return (y==1)|(y==2)
def get(a,k,pool,hashes):
 path=R/pool/a/f'{k}.csv'
 meta=load(path.with_suffix('.json'))
 ck=find(a,k) if a!='D20' else R.parent/'pilot_20'/'D'/find('D',k).relative_to(R/'D')
 hashes[str(path.relative_to(R))]=dict(csv=sha(path),weights=sha(ck),path=str(ck))
 need(meta['csv']==sha(path) and meta['sha']==hashes[str(path.relative_to(R))]['weights'] and meta['k']==k and meta['arm']==('D' if pool=='dev' and a=='D20' else a),'corrupt or mislabelled')
 if a=='D20' and pool=='dev':need(sha(path)==base['source_csv_files'][str(k)]['sha256'],'history mismatch')
 rows=read(path)
 keys=list(map(key,rows))
 need(len(set(keys))==len(keys) and keys==roster(pool),'wrong scenes')
 y=np.array([int(x['y']) for x in rows])
 need(np.isin(y,np.arange(4)).all() and np.bincount(y,minlength=4).tolist()==meta['counts'],'wrong labels')
 return y
from functools import lru_cache
@lru_cache(None)
def roster(pool):
 if pool=='dev':return list(map(key,read(R/'eval/rosters/dev.csv')))
 tbl={int(x['map_id']):key(x) for x in read(R.parent/'manifests/train.csv') if x['is_sdc']=='True'}
 return [tbl[m] for m in load(R/'split.json')[pool]]
def history(hashes):
 past=np.stack([get('D20',k,'dev',hashes) for k in range(10000,100001,10000)],1)
 ok=past==0
 stable=ok[:,-3:].all(1);lost=ok[:,-2]&~ok[:,-1];never=~ok.any(1)
 hist=dict(stable=stable,lost=lost,never=never,other=~(stable|lost|never))
 assert [int(v.sum()) for v in hist.values()]==[518,40,33,177]
 return past,hist
def measures(y,hist=None):
 ok=y==0;cr=mask(y)
 f=dict(success=ok.mean(1),accident=cr.mean(1))
 if hist:
  f.update(gain=(hist['other']|hist['never'])&ok[:,1:].all(1),hurt=hist['stable']&cr.any(1))
 return f
def summarise(y,hist=None):
 ok=y==0;cr=mask(y)
 m=measures(y,hist)
 d=dict(by_node=[np.bincount(a,minlength=4).tolist() for a in y.T],success=int(ok.sum()),accident=int(cr.sum()),minimum=int(ok.sum(0).min()),counts=np.bincount(y.ravel(),minlength=4).tolist())
 if hist:d.update(gain=int(m['gain'].sum()),hurt=int(m['hurt'].sum()))
 return d
def screen(d,a):
 return dict(total=d['success']>=2506,overA=d['success']>=a['success']+31,minimum=d['minimum']>=max(571,a['minimum']),
  crashes=d['accident']<=min(560,a['accident']),stable_gain=d['gain']>=56 and d['gain']>a['gain'],stable_hurt=d['hurt']<=min(65,a['hurt']))
def paired(x,y,hist=None,seed=20261223):
 a=measures(x,hist);b=measures(y,hist)
 delta=np.stack([a[n].astype(float)-b[n] for n in a],1)
 rng=np.random.default_rng(seed)
 draws=np.concatenate([delta[rng.integers(len(x),size=(125,len(x)))].mean(1) for _ in range(80)])
 stats={}
 for i,k in enumerate(a):
  den=len(x) if k in ('gain','hurt') else 100
  stats[k]=[float(delta[:,i].mean()*den),*(np.percentile(draws[:,i]*den,[2.5,97.5]).tolist())]
 return stats,draws
def matrices(pool,nodes,hashes):
 return {a:np.stack([get(a,k,pool,hashes) for k in nodes],1) for a in ['D20','A','D']}
def harm(y):
 return {a:[paired(y['D'][:,j:j+1],y[a][:,j:j+1])[0]['accident'] for j in range(2)] for a in refs}
def significant(u):return all(row[1]>0 for v in u.values() for row in v)
def test():
 d=dict(success=2506,minimum=571,accident=560,gain=56,hurt=65)
 a=dict(success=2475,minimum=571,accident=560,gain=55,hurt=65)
 assert all(screen(d,a).values())
 for k,v in dict(success=2505,minimum=570,accident=561,gain=55,hurt=66).items():assert not all(screen({**d,k:v},a).values())
 for k,v in dict(success=2476,minimum=572,accident=559,gain=56,hurt=64).items():assert not all(screen(d,{**a,k:v}).values())
 arr=np.zeros((6,4),int)
 assert paired(arr,arr)[0]['success']==[0,0,0]
 assert paired(arr,arr+1)[0]['success'][1]>0
 assert not significant(harm(dict(A=arr,D20=arr,D=arr)))
 assert significant(harm(dict(A=arr,D20=arr,D=arr+1)))
 print('SCREEN_TEST_OK')
def lock():
 test()
 b={};past,h=history(b)
 y=np.stack([get('D20',k,'dev',b) for k in nodes],1)
 d=summarise(y,h)
 assert [d[k] for k in ('success','accident','minimum','gain','hurt')]==[2444,560,571,55,65]
 split=load(R/'split.json')
 ids=set()
 for k in ('dev','diagnostic','confirm','initial','uniform'):
  v=set(split[k]);assert not ids&v and len(v)==len(split[k]);ids|=v
 assert len(ids)==8721
 held=[set(s for m,s,t in roster(pool)) for pool in ('dev','confirm','diagnostic')]
 assert [len(z) for z in held]==[768,512,512] and len(set.union(*held))==1792
 ext={r['scenario_id'] for p in (R/'eval/rosters').glob('*.csv') if p.stem!='dev' for r in read(p)}
 assert not ext.intersection(set.union(*held))
 names=['pilot21.py','extra20.py','worker21.py','proof.py','audit20.py','check21.py','joint_readout.py','rolling.py','schedule.csv','baseline.json','gate21.py','fork21.py','locate.py','split.json','eval/rosters/lock.json','evidence/past.json','evidence/control.json','evidence/restart.json','evidence/solver.json','launch21.sh','run.sh','cmd.sh','recipe.json']
 names += [f'{a}/pilot_01/{f}' for a in ['A','D'] for f in ('train.py','pilot_model.py','configs/experiment.json','configs/entropy.json')]
 reg=dict(parent=(R/'logs/parent.sha').read_text(),files={f:sha(R/f) for f in names},control=d,history=b,
   thresholds=base['screen'],config=load(R/'recipe.json'),external_unique=len(ext),universe=len(ids),stage='intermediate')
 w=R/'preregistration.json'
 if w.exists():assert load(w)==reg
 else:
  atomic(w,reg);w.chmod(0o444)
  (R/'evidence/prereg.sha256').write_text(sha(w));(R/'evidence/prereg.sha256').chmod(0o444)
 print('LOCKED',d,sha(w))
def verify():
 w=R/'preregistration.json'
 assert sha(w)==(R/'evidence/prereg.sha256').read_text()
 reg=load(w)
 assert all(sha(R/f)==v for f,v in reg['files'].items())
 assert load(R/'evidence/restart.json')['exact'] and load(R/'evidence/control.json')['equal']
 return reg
def run(phase):
 reg=verify()
 b={};past,h=history(b)
 y=matrices('dev',nodes[:2] if phase=='early' else nodes,b)
 if phase=='early':
  u=harm(y);out=dict(harm=u,check=significant(u),scores={a:summarise(z) for a,z in y.items()},hashes=b)
  atomic(R/'evidence/120k.json',out);print('EARLY',out['scores'],u)
  if significant(u):raise SystemExit(35)
  return
 reports={a:audit(a,140000) for a in ['A','D']}
 stats={a:summarise(z,h) for a,z in y.items()}
 assert stats['D20']==reg['control']
 cv={a:paired(y['D'],y[a],h) for a in refs}
 tests=screen(stats['D'],stats['A'])
 diff={a:v[0] for a,v in cv.items()}
 print('DEV',stats,tests,diff)
 out=dict(prereg=sha(R/'preregistration.json'),inputs=reg,weights_and_csv=b,stats=stats,mechanisms=reports,tests=tests,dev_diff=diff)
 final='FAIL'
 if all(tests.values()):
  if phase=='screen':
   atomic(R/'evidence/screen.json',out);raise SystemExit(36)
  z=matrices('confirm',nodes,b)
  confirm={a:summarise(v) for a,v in z.items()}
  conf={a:paired(z['D'],z[a]) for a in refs}
  out.update(confirmation=confirm,confirm_diff={a:v[0] for a,v in conf.items()})
  direction=all(confirm['D']['success']>confirm[a]['success'] and confirm['D']['accident']<=confirm[a]['accident'] for a in refs)
  if direction:
   final='PASS'
   if min(v['success'][1] for v in diff.values())<=0:
    combined={}
    for a in refs:
     # Advance the same stream past the 768-map stratum, then draw the 512-map stratum.
     rng=np.random.default_rng(20261223)
     for _ in range(80):rng.integers(768,size=(125,768))
     trial=paired(z['D'],z[a],seed=rng)[1]
     bts=(768*cv[a][1][:,:2]+512*trial)/1280
     combined[a]=np.percentile(100*bts,[2.5,97.5],axis=0).tolist()
     if combined[a][0][0]<=0:final='INCONCLUSIVE'
    out['joint_ci']=combined
  else:final='FAIL'
 out.update(decision=final,formal_authorized=False)
 if final=='PASS':
  out['decision']='PENDING_INDEPENDENT_REVIEW'
 atomic(R/'stage1_gate.json',out)
 print('DECISION',out['decision'])
if __name__=='__main__':
 m=sys.argv[1]
 if m=='lock':lock()
 elif m=='verify':verify()
 elif m=='test':test()
 else:run(m)
