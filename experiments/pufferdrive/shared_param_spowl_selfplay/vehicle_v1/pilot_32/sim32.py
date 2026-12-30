"""Native all-car feedback. Every job controls a whole scene from reset."""
from net32 import *
from isolate32 import pool
import sys,numpy as np
guard()
os.environ['P11_WOMD']='0'
sys.path.insert(0,str(HOME.parent/'pilot_11'))
import model11
from common_sp import enforce_strict_fp32,EVAL_SEED
model11.env._private_bridge.__globals__['BUILD']=J/'cache'
torch.set_num_threads(1)
enforce_strict_fp32(EVAL_SEED,label=RUN+'-search')
assert EVAL_SEED==20261119
def job(m,kind='base',cars=(),start=0,end=90,src='C',delta=(0.,0.),**extra):
 return dict(m=int(m),kind=kind,cars=list(map(int,cars)),start=int(start),end=int(end),src=src,delta=list(map(float,delta)),**extra)
def outputs(model,x):
 # Same GEMM dimensions across replays, including one-car counterfactuals.
 n=len(x);pad=(-n)%64
 if pad:x=np.pad(x,((0,pad),(0,0)))
 return model(torch.from_numpy(x)).tanh().numpy()[:n]
class Sim:
 def __init__(self,actors):
    self.actors=actors;self.count=0;self.frames=0
 @torch.inference_mode()
 def drive(self,jobs):
    for i in range(0,len(jobs),32):
        yield from self.batch(jobs[i:i+32])
 @torch.inference_mode()
 def batch(self,js):
    ids=[q['m'] for q in js];n=len(ids)
    assert set(ids)<=pool
    env=model11.VehicleEnv(str(HOME/'maps'),n,EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
    try:
        assert env.max_steps==90 and all(e.dt==.1 for e in env.envs)
        active=env.active_mask.astype(bool)
        lane,slot=np.nonzero(active);N=len(slot);sizes=active.sum(1);offset=np.r_[0,sizes.cumsum()]
        assert (slot==np.arange(N)-offset[lane]).all()
        take=np.zeros(N,bool);begin=np.zeros(N,int);finish=np.zeros(N,int);delta=np.zeros((N,2),'f')
        src=np.full(N,'C',dtype=object);base=js[0]['kind']=='base'
        for i,q in enumerate(js):
            v=np.asarray(q['cars'],int)
            assert (v<sizes[i]).all()
            v=v+offset[i];take[v]=True;begin[v]=q['start'];finish[v]=q['end'];src[v]=q['src'];delta[v]=q['delta']
        keys=[(self.actors[k],src==k) for k in sorted(set(src)-{'C'})]
        X=np.zeros((N,90,1126),'f');A=np.zeros((N,90,2),'f');D=np.zeros_like(A)
        E=np.zeros((N,90),np.uint8);Y=np.full(N,-1,int);T=np.zeros(N,int)
        if base:xy=np.zeros((N,90,2),'f')
        a=np.zeros((*active.shape,2),'f')
        for t in range(90):
            live=Y<0
            if not live.any():break
            enabled=np.bincount(lane[live],minlength=n)>0;use=enabled[lane]
            obs=env.actor_observations()[active]
            X[use,t]=obs[use]
            if base:
                for i in np.where(enabled)[0]:
                    xy[offset[i]:offset[i+1],t]=env.dump(i)[:sizes[i],6:8]
            center=outputs(self.actors['C'],obs[use])
            a[active]=0;a[lane[use],slot[use]]=center
            mixed=take & use & (begin<=t) & (finish>t)
            # Full-scene raw donor remains a raw autonomous policy after scoring.
            # Short switch trials only intervene before the switched car's first outcome.
            if not base:mixed &= live | (finish==90)
            if mixed.any():
                alt=a[active].copy()
                for actor,mask in keys:
                    ix=mixed&mask
                    if ix.any():alt[ix]=outputs(actor,obs[ix])
                alt[mixed]=(alt[mixed]+delta[mixed]).clip(-1,1)
                D[mixed,t]=alt[mixed]-a[lane[mixed],slot[mixed]]
                a[active]=alt
            A[:,t]=a[active]
            u=env.step_all_agents(a,enabled)
            hit=u['events'][active];goal=u['reached'][active].astype(bool)
            E[live,t]=(2*(hit[live]>0)+goal[live]).astype('u1')
            done=live&((hit>0)|u['terminated'][active].astype(bool)|u['truncated'][active].astype(bool))
            Y[done]=np.where(hit[done]>0,hit[done],np.where(goal[done],0,3));T[done]=t+1
            self.frames+=int(enabled.sum())
        assert (Y>=0).all() and np.isfinite(X).all() and np.isfinite(A).all()
        self.count+=n;out=[]
        for i,q in enumerate(js):
            v=slice(offset[i],offset[i+1])
            end=int(T[v].max())
            r=dict(job=q,m=ids[i],ids=env.track_ids[i,:sizes[i]].copy(),y=Y[v].copy(),T=T[v].copy(),
                x=X[v,:end].copy(),a=A[v,:end].copy(),d=D[v,:end].copy(),event=E[v,:end].copy())
            if base:r['xy']=xy[v,:end].copy()
            out.append(r)
        return out
    finally:env.close()
if __name__=='__main__':
 c,d=get_actor(0);s=Sim({'C':c})
 ids=sorted(pool)[:12];js=[job(i) for i in ids];t=time.time()
 r=list(s.drive(js));u=list(s.drive(js[::-1]))[::-1]
 for a,b in zip(r,u):
    for f in ('ids','x','a','y','T','xy'):
        assert np.array_equal(a[f],b[f]),(f,a['m'],np.max(abs(a[f]-b[f])))
 print('PASS',s.count,sum(map(lambda a:len(a['T']),r)),s.frames,d,time.time()-t)
