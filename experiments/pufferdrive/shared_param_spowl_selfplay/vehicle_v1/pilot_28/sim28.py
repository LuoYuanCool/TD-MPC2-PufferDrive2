"""Only this CPU process may touch the log-traffic simulator. Snapshots from this run."""
from net28 import *
import sys,numpy as np,csv,time
import collect17 as s
from cohorts17 import initial,directory
from all_agents_env import DDR_PARAMS_PATH
s.device='cpu';s.TROOT=str(HOME/'maps');torch.set_num_threads(1)
s.enforce_strict_fp32(s.EVAL_SEED,label='P28-WOMD')
ddr=json.loads(DDR_PARAMS_PATH.read_text())
pool=set(json.loads((HOME/'rosters/legal.json').read_text())['train'])
pool-=set(json.loads((HOME/'watch.json').read_text()))
splits=json.loads((HOME/'split.json').read_text())
assert len(pool)==5428 and not any(pool.intersection(x) for x in [splits[g] for g in ('diagnostic','dev','confirm','initial')])
class Driver:
 def __init__(self,k):
    ar=load(J/f'actors/{k}.pt')
    self.pi=ar['model'].eval().requires_grad_(False);self.sha=ar['hash'];self.k=k;self.count=0
    assert k==ar['k'] and ar['run']==RUN and self.sha==digest(self.pi)
 @torch.inference_mode()
 def drive(self,jobs,ev=False,folder=None):
    # each job is (map, absolute tape, coefficient mask, additive offsets)
    results=[]
    for offset in range(0,len(jobs),48):
        js=jobs[offset:offset+48];n=len(js)
        rows=[j[0] if ev else s.roster[j[0]] for j in js]
        if not ev: assert all(j[0] in pool for j in js)
        env=s.environment(rows,folder or s.TROOT)
        try:
            self.count+=n
            X=np.zeros((n,90,1126),'f');Y=np.full(n,-1,int);T=np.zeros(n,int)
            A=np.zeros((n,90,2),'f');P=A.copy();tape=A.copy();add=A.copy()
            M=np.zeros((n,90,1),'f');z=np.zeros((48,1126),'f')
            info=np.zeros((n,90,10),'f');D=np.zeros((n,90),'f')
            for i,(m,b,w,v) in enumerate(js):
                if b is not None:
                    tape[i,:len(b)]=b;M[i,:len(w),0]=w
                if v is not None:add[i,:len(v)]=v
                if not ev:
                    dist=initial(HOME/'maps',m)['initial_distance']
                    info[i,:,6]=ddr['goal_weight']*min(1.,max(0.,(dist-env.cfg['goal_radius'])/ddr['goal_ramp_m']))
            for t in range(90):
                on=Y<0
                if not on.any(): break
                z[:n]=env.actor_observations()[:,0]
                X[on,t]=z[:n][on]
                raw=self.pi(torch.from_numpy(z))[:n].tanh().numpy()
                P[on,t]=raw[on]
                a=np.zeros((n,env.cap,2),'f')
                a[:,0]=np.clip((1-M[:,t])*raw+M[:,t]*tape[:,t]+add[:,t],-1,1)
                A[on,t]=a[on,0]
                u=env.step_all_agents(a,on)
                hit=u['events'][:,0];reached=u['reached'][:,0];end=u['terminated'][:,0].astype(bool)|u['truncated'][:,0].astype(bool)
                done=on&((hit>0)|end)
                Y[done]=np.where(hit[done]>0,hit[done],np.where(reached[done],0,3));T[done]=t+1
                if not ev:
                    q=info[:,t]
                    q[:,0]=reached;q[:,1]=u['truncated'][:,0];q[:,2]=hit!=0;q[:,3]=u['time_limit'][:,0]
                    q[:,4]=u['reward_terms']['goal'][:,0];q[:,5]=1;q[:,7]=hit;q[:,8]=hit==0;q[:,9]=u['rewards_ddr'][:,0]
                    D[:,t]=u['kinematics']['goal_distance_m'][:,0]
            assert (Y>=0).all() and np.isfinite(A).all()
            for i,j in enumerate(js):
                end=int(T[i]);r=dict(m=j[0],T=end,y=int(Y[i]))
                if not ev:
                    r.update(x=X[i,:end].copy(),a=A[i,:end].copy(),p=P[i,:end].copy(),q=info[i,:end].copy(),dist=D[i,:end].copy(),w=M[i,:end,0].copy())
                    assert np.isfinite(r['x']).all() and np.isfinite(r['q']).all()
                results.append(r)
        finally:env.close()
    return results
def free(m):return (m,None,None,None)
def evaluate(k,split):
 d=Driver(k)
 if split=='replication':
    assert k==350000
    f=HOME/'official/replication.csv';lock=json.loads((HOME/'official/lock.json').read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==lock['hashes'][split]
    rows=list(csv.DictReader(f.open()));folder=directory(split);assert len(rows)==3072
 else:
    rows=[s.roster[i] for i in splits[split]];folder=s.TROOT
    assert len(rows)==(768 if split=='dev' else 512)
 y=d.drive([free(m) for m in rows],True,folder)
 out=J/f'eval/{split}_{k}'
 with out.with_suffix('.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['map_id','scenario_id','track_id','y','steps'])
    for u in y:w.writerow([u['m'][a] for a in ['map_id','scenario_id','track_id']]+[u['y'],u['T']])
 r=dict(run=RUN,k=k,sha=d.sha,split=split,n=len(y),counts=np.bincount([t['y'] for t in y],minlength=4).tolist(),seed=s.EVAL_SEED)
 atom(out.with_suffix('.json'),r,True);print(r,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='probe':
    d=Driver(0);o=d.drive([free(m) for m in sorted(pool)[:48]])
    print('WOMD',len(o),[q['y'] for q in o],o[0]['q'][-1],o[0]['x'][0,-5:],splits.keys())
 else:evaluate(int(sys.argv[2]),sys.argv[1])
