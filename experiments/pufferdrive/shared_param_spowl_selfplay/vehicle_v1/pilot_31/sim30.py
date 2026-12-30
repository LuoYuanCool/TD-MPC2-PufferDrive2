"""Only this CPU process may touch the log-traffic simulator. Snapshots from this run."""
from net30 import *
guard()
import sys,numpy as np,csv,time
import collect17 as s
from cohorts17 import initial,directory
from all_agents_env import DDR_PARAMS_PATH
s.device='cpu';s.TROOT=str(HOME/'maps');torch.set_num_threads(1)
s.enforce_strict_fp32(s.EVAL_SEED,label=RUN+'-WOMD')
ddr=json.loads(DDR_PARAMS_PATH.read_text())
pool=set(json.loads((HOME/'rosters/legal.json').read_text())['train'])
pool-=set(json.loads((HOME/'watch.json').read_text()))
splits=json.loads((HOME/'split.json').read_text())
assert len(pool)==5428 and not any(pool.intersection(x) for x in [splits[g] for g in ('diagnostic','dev','confirm','initial')])
from cohorts17 import key
assert s.EVAL_SEED==20261119
def verify():
 rows=[]
 for i in sorted(pool):
    r=initial(HOME/'maps',i)
    assert key(r)==key(s.roster[i]),i
    rows.append(r)
 assert all((HOME/'maps'/f'map_{i:03d}.bin').is_file() for i in range(10000))
 with (J/'proof/pool.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 h={};ids={r['scenario_id'] for r in rows}
 for name,d in json.loads((HOME/'official/lock.json').read_text())['hashes'].items():
    path=HOME/f'official/{name}.csv';assert sha(path)==d
    ext=list(csv.DictReader(path.open()))
    assert not ids.intersection(r['scenario_id'] for r in ext)
    if name=='dev':assert set(map(key,ext))=={key(s.roster[i]) for i in splits[name]}
    h[name]=dict(n=len(ext),sha=d)
 atom(J/'proof/isolation.json',dict(official=h,ids=len(rows),normal=10000,dev_exposed_to_native_pool=768,
      hashes={p:sha(HOME/p) for p in ('watch.json','rosters/legal.json','split.json')}),True)
 print('LEGAL',len(rows),len(ids),h)
def job(m,src='C',**kw):return dict(m=m,src=src,**kw)
class Simulator:
 def __init__(self,c):
    self.actors={'C':c.eval()};self.count=0;self.frames=0;self.calls=0
 @torch.inference_mode()
 def drive(self,jobs,folder=None):
    ev=folder is not None
    result=[]
    for start in range(0,len(jobs),48):
        js=jobs[start:start+48];n=len(js)
        rows=[j['m'] if ev else s.roster[j['m']] for j in js]
        if not ev:assert all(j['m'] in pool for j in js)
        env=s.environment(rows,folder if ev else s.TROOT)
        try:
            assert all(d.dt==.1 for d in env.envs)
            self.count+=n
            X=np.zeros((n,90,1126),'f');Y=np.full(n,-1,int);T=np.zeros(n,int)
            A=np.zeros((n,90,2),'f');P=A.copy()
            z=np.zeros((48,1126),'f')
            keys=sorted(set(j['src'] for j in js)-{'C'})
            by={p:np.array([j['src']==p for j in js]) for p in keys}
            mix=np.zeros_like(A);add=mix.copy();probe=mix.copy();fixed=np.full_like(A,np.nan)
            for i,j in enumerate(js):
                a,b=j.get('interval',(0,90))
                mix[i,a:b]=j.get('mask',(1,1))
                if 'bias' in j:add[i]=j['bias']*mix[i]
                if 'probe' in j:probe[i]=j['probe']
                if 'fixed' in j:
                    t=j['root'];fixed[i,t:t+len(j['fixed'])]=j['fixed']
            for t in range(90):
                alive=Y<0
                if not alive.any():break
                z[:n]=env.actor_observations()[:,0]
                X[alive,t]=z[:n][alive]
                center=self.actors['C'](torch.from_numpy(z)).tanh().numpy()[:n]
                P[alive,t]=center[alive]
                raw=center.copy()
                for k in keys:
                    if (by[k]&alive).any():raw[by[k]]=self.actors[k](torch.from_numpy(z)).tanh().numpy()[:n][by[k]]
                act=np.clip(np.where(mix[:,t]>0,raw,center)+add[:,t],-1,1)
                act=np.where(np.isfinite(fixed[:,t]),fixed[:,t],np.clip(act+probe[:,t],-1,1))
                a=np.zeros((n,env.cap,2),'f');a[:,0]=act
                A[alive,t]=act[alive]
                u=env.step_all_agents(a,alive)
                hit=u['events'][:,0];reached=u['reached'][:,0];end=u['terminated'][:,0].astype(bool)|u['truncated'][:,0].astype(bool)
                done=alive&((hit>0)|end)
                Y[done]=np.where(hit[done]>0,hit[done],np.where(reached[done],0,3));T[done]=t+1
                self.frames+=int(alive.sum());self.calls+=n
            assert (Y>=0).all() and np.isfinite(A).all()
            for i,j in enumerate(js):
                end=int(T[i]);r=dict(m=j['m'],T=end,y=int(Y[i]))
                if not ev:
                    r.update(x=X[i,:end].copy(),a=A[i,:end].copy(),p=P[i,:end].copy(),j=j)
                    assert np.isfinite(r['x']).all()
                result.append(r)
        finally:env.close()
    return result
if __name__=='__main__':verify()
